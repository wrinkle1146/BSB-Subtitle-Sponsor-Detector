"""Evaluate trained mmBERT-small checkpoint on validation and test splits."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForTokenClassification

from bsb_detector.model.postprocess import POSTPROCESS_DEFAULTS, evaluate_predictions, merge_and_filter_cues
from bsb_detector.model.train import PackedWindowDataset, predict_video_cue_probs, resolve_amp, resolve_device

REPO_ROOT = Path(__file__).resolve().parents[3]

# Recorded in the report. Do not derive this from the loaded model's `_name_or_path`:
# `from_pretrained(<local dir>)` sets it to an absolute local path, which must not leak
# into the published reports.
BASE_MODEL_ID = "jhu-clsp/mmBERT-small"


def _slice_eval(
    meta: list[dict[str, Any]],
    cue_probs: list[np.ndarray],
    key: str,
    threshold: float,
    merge_gap: float,
    min_dur: float,
) -> dict[str, Any]:
    buckets: dict[str, tuple[list[dict[str, Any]], list[np.ndarray]]] = {}
    for m, cp in zip(meta, cue_probs):
        val = str(m.get(key, "unknown"))
        if val not in buckets:
            buckets[val] = ([], [])
        buckets[val][0].append(m)
        buckets[val][1].append(cp)
    return {
        k: evaluate_predictions(v[0], v[1], threshold=threshold, merge_gap=merge_gap, min_dur=min_dur)
        for k, v in sorted(buckets.items())
    }


def _collect_false_positives(
    meta: list[dict[str, Any]],
    cue_probs: list[np.ndarray],
    threshold: float,
    merge_gap: float,
    min_dur: float,
    limit: int = 20,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for m, cp in zip(meta, cue_probs):
        if m.get("positives"):
            continue
        spans = merge_and_filter_cues(m["cues"], cp, threshold, merge_gap=merge_gap, min_dur=min_dur)
        if not spans:
            continue
        cues = m["cues"]
        for s0, s1 in spans:
            text_excerpt = " ".join(
                str(c.get("content", "")).strip()
                for c, p in zip(cues, cp)
                if float(c["to"]) > s0 and float(c["from"]) < s1 and float(p) >= threshold
            )[:240]
            cases.append(
                {
                    "videoID": m.get("videoID"),
                    "source": m.get("source"),
                    "pred_span": [round(s0, 2), round(s1, 2)],
                    "max_cue_prob": round(float(np.max(cp)), 4) if len(cp) else 0.0,
                    "text_excerpt": text_excerpt,
                }
            )
            if len(cases) >= limit:
                return cases
    return cases


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate trained mmBERT-small sponsor detector.")
    p.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "checkpoints" / "best")
    p.add_argument("--packed-dir", type=Path, default=REPO_ROOT / "data" / "packed")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "mmbert-eval-report.json")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    use_amp, amp_dtype = resolve_amp(device, "bf16")

    model = AutoModelForTokenClassification.from_pretrained(args.checkpoint).to(device)
    merge_gap = float(POSTPROCESS_DEFAULTS["merge_gap_seconds"])
    min_dur = float(POSTPROCESS_DEFAULTS["min_duration_seconds"])
    thresholds = [0.50, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

    val_ds = PackedWindowDataset(args.packed_dir / "val_windows.npz")
    with (args.packed_dir / "val_meta.pkl").open("rb") as f:
        val_meta = pickle.load(f)
    val_probs = predict_video_cue_probs(model, val_ds, val_meta, args.batch_size, device, use_amp, amp_dtype)

    test_ds = PackedWindowDataset(args.packed_dir / "test_windows.npz")
    with (args.packed_dir / "test_meta.pkl").open("rb") as f:
        test_meta = pickle.load(f)
    test_probs = predict_video_cue_probs(model, test_ds, test_meta, args.batch_size, device, use_amp, amp_dtype)

    report: dict[str, Any] = {
        "model": BASE_MODEL_ID,
        "postprocess": POSTPROCESS_DEFAULTS,
        "val_sweep": [
            evaluate_predictions(val_meta, val_probs, threshold=t, merge_gap=merge_gap, min_dur=min_dur)
            for t in thresholds
        ],
        "test_sweep": [
            evaluate_predictions(test_meta, test_probs, threshold=t, merge_gap=merge_gap, min_dur=min_dur)
            for t in thresholds
        ],
        "test_by_source_090": _slice_eval(test_meta, test_probs, "source", 0.90, merge_gap, min_dur),
        "test_by_source_095": _slice_eval(test_meta, test_probs, "source", 0.95, merge_gap, min_dur),
        "test_by_tier_090": _slice_eval(test_meta, test_probs, "label_tier", 0.90, merge_gap, min_dur),
        "clean_fp_examples_090": _collect_false_positives(test_meta, test_probs, 0.90, merge_gap, min_dur, limit=20),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    rec = [r for r in report["test_sweep"] if r["threshold"] == 0.9][0]
    print(
        f"Test @0.90: cue_f1={rec['cue_f1']} span_f1@0.5={rec['span_f1_50']} "
        f"span_f1@0.75={rec['span_f1_75']} mae={rec['boundary_mae_sec']}s "
        f"clean_fp={rec['clean_fp_videos']}/{rec['clean_videos']}"
    )


if __name__ == "__main__":
    main()
