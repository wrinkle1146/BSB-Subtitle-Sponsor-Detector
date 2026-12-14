"""Train jhu-clsp/mmBERT-small token classification model on packed subtitle windows."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import yaml
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from bsb_detector.model.postprocess import (
    POSTPROCESS_DEFAULTS,
    aggregate_cue_probs,
    evaluate_predictions,
    stitch_bidirectional_token_probs,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    """Select CUDA, MPS, or CPU automatically unless an explicit device is requested."""
    req = requested.lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if req == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
    return torch.device(req)


def resolve_amp(device: torch.device, precision: str = "bf16") -> tuple[bool, torch.dtype]:
    """Return (enabled, dtype) for torch.amp.autocast on the selected device."""
    prec = precision.lower()
    if device.type not in ("cuda", "mps"):
        return False, torch.float32
    if prec == "bf16":
        return True, torch.bfloat16
    if prec == "fp16":
        return True, torch.float16
    return False, torch.float32


class PackedWindowDataset(Dataset):
    def __init__(self, npz_path: Path) -> None:
        data = np.load(npz_path)
        self.input_ids = data["input_ids"]
        self.attention_mask = data["attention_mask"]
        self.labels = data["labels"]
        self.vid_idx = data["vid_idx"]
        self.starts = data["starts"]
        self.vlens = data["vlens"]

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.from_numpy(self.input_ids[idx].astype(np.int64)),
            "attention_mask": torch.from_numpy(self.attention_mask[idx].astype(np.int64)),
            "labels": torch.from_numpy(self.labels[idx].astype(np.int64)),
        }


@torch.no_grad()
def predict_video_cue_probs(
    model: nn.Module,
    ds: PackedWindowDataset,
    meta: list[dict[str, Any]],
    batch_size: int = 16,
    device: torch.device | None = None,
    use_bf16: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> list[np.ndarray]:
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    use_cuda = device.type == "cuda"
    amp_device = device.type if device.type in ("cuda", "mps") else "cpu"
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2 if use_cuda else 0,
        pin_memory=use_cuda,
    )
    all_probs: list[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=use_cuda)
        attention_mask = batch["attention_mask"].to(device, non_blocking=use_cuda)
        with torch.amp.autocast(amp_device, dtype=amp_dtype, enabled=use_bf16 and device.type in ("cuda", "mps")):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = torch.softmax(logits.float(), dim=-1)[..., 1].cpu().numpy()
        all_probs.append(probs)

    win_probs = np.concatenate(all_probs, axis=0)
    per_vid_indices: list[list[int]] = [[] for _ in range(len(meta))]
    for wi, vi in enumerate(ds.vid_idx):
        per_vid_indices[int(vi)].append(wi)

    cue_probs_list: list[np.ndarray] = []
    for vi, m in enumerate(meta):
        idxs = per_vid_indices[vi]
        tok_probs = stitch_bidirectional_token_probs(
            [win_probs[w] for w in idxs],
            [int(ds.starts[w]) for w in idxs],
            [int(ds.vlens[w]) for w in idxs],
            int(m["total_tokens"]),
        )
        cue_probs_list.append(aggregate_cue_probs(tok_probs, m["cue_spans"]))
    return cue_probs_list


def build_optimizer(
    model: nn.Module,
    lr_backbone: float,
    lr_head: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    no_decay = ("bias", "LayerNorm.weight", "norm.weight", "layer_norm.weight")
    groups: list[dict[str, Any]] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr = lr_head if "classifier" in name else lr_backbone
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay
        groups.append({"params": [param], "lr": lr, "weight_decay": wd})
    return torch.optim.AdamW(groups)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train mmBERT-small sponsor segment detector.")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "train.yaml")
    p.add_argument("--packed-dir", type=Path, default=REPO_ROOT / "data" / "packed")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "checkpoints" / "best")
    p.add_argument("--history-out", type=Path, default=REPO_ROOT / "docs" / "mmbert-train-history.json")
    p.add_argument("--eval-every-steps", type=int, default=200)
    p.add_argument("--log-every-steps", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=0, help="Stop after N optimizer steps (0 = full epochs).")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(args.device)
    use_amp, amp_dtype = resolve_amp(device, str(cfg.get("precision", "bf16")))
    use_cuda = device.type == "cuda"
    amp_device = device.type if device.type in ("cuda", "mps") else "cpu"

    model_id = str(cfg["model_id"])
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForTokenClassification.from_pretrained(
        model_id,
        num_labels=int(cfg.get("num_labels", 2)),
        id2label={0: "non_sponsor", 1: "sponsor"},
        label2id={"non_sponsor": 0, "sponsor": 1},
    ).to(device)

    train_ds = PackedWindowDataset(args.packed_dir / "train_windows.npz")
    val_ds = PackedWindowDataset(args.packed_dir / "val_windows.npz")
    with (args.packed_dir / "val_meta.pkl").open("rb") as f:
        val_meta = pickle.load(f)

    micro_batch = int(cfg.get("micro_batch", 8))
    grad_accum = int(cfg.get("grad_accum", 4))
    eval_batch = int(cfg.get("eval_batch", 16))
    epochs = float(cfg.get("epochs", 4.0))
    patience = int(cfg.get("patience", 4))

    train_loader = DataLoader(
        train_ds,
        batch_size=micro_batch,
        shuffle=True,
        num_workers=2 if use_cuda else 0,
        pin_memory=use_cuda,
        drop_last=False,
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_opt_steps = max(1, int(math.ceil(steps_per_epoch * epochs)))
    warmup_steps = int(total_opt_steps * float(cfg.get("warmup_ratio", 0.05)))

    print(
        f"Training {model_id} on device={device} (amp={use_amp}, dtype={amp_dtype}, "
        f"total_opt_steps={total_opt_steps}, max_steps={args.max_steps or 'full'})",
        flush=True,
    )

    optimizer = build_optimizer(
        model,
        lr_backbone=float(cfg.get("lr_backbone", 3.0e-5)),
        lr_head=float(cfg.get("lr_head", 3.0e-4)),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)
    class_weights = torch.tensor([1.0, float(cfg.get("pos_weight", 3.5))], device=device, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.history_out.parent.mkdir(parents=True, exist_ok=True)

    best_score = (-1.0, -1.0)
    stale_evals = 0
    opt_step = 0
    history: list[dict[str, Any]] = []
    t_start = time.time()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(math.ceil(epochs)):
        running_loss = 0.0
        running_batches = 0
        log_loss = 0.0
        log_batches = 0
        for step_idx, batch in enumerate(train_loader):
            if opt_step >= total_opt_steps or (args.max_steps > 0 and opt_step >= args.max_steps):
                break
            input_ids = batch["input_ids"].to(device, non_blocking=use_cuda)
            attention_mask = batch["attention_mask"].to(device, non_blocking=use_cuda)
            labels = batch["labels"].to(device, non_blocking=use_cuda)

            with torch.amp.autocast(amp_device, dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
                scaled_loss = loss / grad_accum

            scaled_loss.backward()
            loss_val = float(loss.item())
            running_loss += loss_val
            running_batches += 1
            log_loss += loss_val
            log_batches += 1

            is_step_boundary = ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(train_loader))
            if not is_step_boundary:
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            should_eval = (
                (opt_step % args.eval_every_steps == 0)
                or (opt_step >= total_opt_steps)
                or (args.max_steps > 0 and opt_step >= args.max_steps)
            )
            if args.log_every_steps > 0 and opt_step % args.log_every_steps == 0 and not should_eval:
                print(
                    f"[step {opt_step}/{total_opt_steps}] loss={log_loss / max(1, log_batches):.4f} "
                    f"elapsed={time.time() - t_start:.1f}s",
                    flush=True,
                )
                log_loss = 0.0
                log_batches = 0

            if should_eval:
                cue_probs = predict_video_cue_probs(
                    model, val_ds, val_meta, eval_batch, device, use_amp, amp_dtype
                )
                val_metrics = evaluate_predictions(
                    val_meta,
                    cue_probs,
                    threshold=float(POSTPROCESS_DEFAULTS["recommended_threshold"]),
                    merge_gap=float(POSTPROCESS_DEFAULTS["merge_gap_seconds"]),
                    min_dur=float(POSTPROCESS_DEFAULTS["min_duration_seconds"]),
                )
                avg_loss = running_loss / max(1, running_batches)
                running_loss = 0.0
                running_batches = 0
                log_loss = 0.0
                log_batches = 0
                record = {
                    "step": opt_step,
                    "epoch": round(epoch + (step_idx + 1) / len(train_loader), 3),
                    "train_loss": round(avg_loss, 4),
                    "elapsed_sec": round(time.time() - t_start, 1),
                    "val_at_090": val_metrics,
                }
                history.append(record)
                print(
                    f"[step {opt_step}/{total_opt_steps}] loss={avg_loss:.4f} "
                    f"val_cue_f1={val_metrics['cue_f1']:.4f} val_span_f1@0.5={val_metrics['span_f1_50']:.4f} "
                    f"elapsed={time.time() - t_start:.1f}s",
                    flush=True,
                )

                cur_score = (val_metrics["span_f1_50"], val_metrics["cue_f1"])
                if cur_score > best_score:
                    best_score = cur_score
                    stale_evals = 0
                    model.save_pretrained(args.output_dir)
                    tokenizer.save_pretrained(args.output_dir)
                else:
                    stale_evals += 1

                args.history_out.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
                if device.type == "mps":
                    torch.mps.empty_cache()
                model.train()
                if stale_evals >= patience:
                    print(f"Early stopping at step {opt_step} (best span_f1@0.5={best_score[0]:.4f}).")
                    return
                if args.max_steps > 0 and opt_step >= args.max_steps:
                    print(f"Reached --max-steps={args.max_steps}, stopping.")
                    return


if __name__ == "__main__":
    main()
