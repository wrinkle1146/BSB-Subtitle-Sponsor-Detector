"""Stage Hugging Face Model Hub and optional Dataset Hub release bundles locally.

The dataset bundle is **labels only**: video identifiers, cue timings and sponsor
segment annotations. Subtitle text is never copied into the bundle, because the
transcripts are third-party copyrighted material that we have no license to
redistribute. Users rebuild the text side themselves with
``bsb_detector.data.fetch_pipeline`` (see the generated dataset card).
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path
from typing import Any, TextIO

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")

# Cross-links between the GitHub code repo and the two Hugging Face repos.
GITHUB_URL = "https://github.com/wrinkle1146/BSB-Subtitle-Sponsor-Detector"
HF_REPO_ID = "wrinkle1146/BSB-Subtitle-Sponsor-Detector"
HF_MODEL_URL = f"https://huggingface.co/{HF_REPO_ID}"
HF_DATASET_URL = f"https://huggingface.co/datasets/{HF_REPO_ID}"

MODEL_CARD_TEMPLATE = """---
language:
- zh
- en
license: mit
base_model: jhu-clsp/mmBERT-small
library_name: transformers.js
pipeline_tag: token-classification
datasets:
- __HF_REPO_ID__
tags:
- onnx
- webgpu
- transformers.js
- sponsor-detection
- modernbert
---

# BSB Subtitle Sponsor Detector

Fine-tuned `jhu-clsp/mmBERT-small` (0.14B bidirectional ModernBERT encoder) for detecting
embedded sponsor segments in Bilibili video subtitles, packaged for in-browser WebGPU
and WASM inference with `@huggingface/transformers`.

## Links

| | |
| --- | --- |
| **Code, training & evaluation pipeline** | [__GITHUB_URL__](__GITHUB_URL__) |
| **Labels dataset (no subtitle text)** | [__HF_DATASET_URL__](__HF_DATASET_URL__) |
| **Base model** | [jhu-clsp/mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small) |

## Key Files

| File | Variant | Devices | Size |
| --- | --- | --- | ---: |
| `onnx/model_q4f16.onnx` + `.onnx_data` | hybrid 4-bit `GatherBlockQuantized` embeddings + 8-bit `MatMulNBits` backbone + fp16 head | WebGPU | ~103 MB |
| `onnx/model_fp16.onnx` + `.onnx_data` | fp16 universal weights | WebGPU, WASM | ~282 MB |
| `onnx/model_int8.onnx` + `.onnx_data` | dynamic int8 (`ai.onnx` `DynamicQuantizeLinear` + `MatMulInteger`, excluding `mlp/Wo` & head) | WASM, WebGPU | ~171 MB |
| `onnx/model.onnx` + `.onnx_data` | fp32 reference weights | WASM, WebGPU | ~563 MB |

Plus the shared files consumed alongside every variant:

- `config.json` — `model_type: modernbert`, `hidden_size: 384`, `id2label` = `{0: non_sponsor, 1: sponsor}`
- `tokenizer.json` / `tokenizer_config.json`
- `postprocess.json`: sliding-window & cue stitching contract (`window_size=1024`,
  `window_overlap=128`, `stitch_policy=bidirectional_max_margin`, `recommended_threshold=0.90`)

This repository ships **ONNX weights only** — no PyTorch `model.safetensors`. Load it with
`@huggingface/transformers` (transformers.js) or `onnxruntime`; `transformers` + `torch`
`from_pretrained` will not find PyTorch weights here.

Downstream consumer: the optional on-device sponsor detection in
[wrinkle1146/BilibiliSponsorBlock](https://github.com/wrinkle1146/BilibiliSponsorBlock)
(`src/ai/`, Chromium MV3 offscreen worker) fetches these files from
`https://huggingface.co/__HF_REPO_ID__/resolve/main/<file>`.

## Usage

```js
import { AutoTokenizer, AutoModelForTokenClassification } from '@huggingface/transformers';

const tokenizer = await AutoTokenizer.from_pretrained('__HF_REPO_ID__');
const model = await AutoModelForTokenClassification.from_pretrained('__HF_REPO_ID__', {
  dtype: 'q4f16',
  device: 'webgpu',
});
```

Concatenate subtitle cues with `"\\n"`, slide 1024-token windows (`overlap=128`), stitch
per-token `P(sponsor)` with `bidirectional_max_margin`, average per cue, threshold at `0.90`
(`0.95` for conservative precision), then merge gaps `<= 6s` and drop spans `< 5s`.

## Test Metrics (1,363 videos @ threshold 0.90)

Trained on 26,911 videos (22,619 `bili_cc` + 7,018 `whisper`; `whisper` side transcribed with
`faster-whisper large-v3-turbo` sequential VAD decoding).

- Cue F1: `0.9432` (Precision `0.9765`, Recall `0.9122`)
- Span F1 (IoU >= 0.50): `0.9267` (`bili_cc` `0.9323`, `whisper` `0.9087`)
- Span F1 (IoU >= 0.75): `0.8872` (`bili_cc` `0.8916`)
- Boundary MAE: `1.905s` (`bili_cc` `1.838s`)
- Clean-video False Positive Rate: `1.27%` (`4 / 314` at threshold `0.90`; `3–4 / 314` across thresholds `0.80–0.95`)
- Browser WebGPU latency (RTX 4070 Ti, `q4f16`, `seq=1024`): `24.5 ms` p50 / `27.9 ms` p95 (`mean |Δp| = 0.00074`); `fp16`: `23.9 ms` / `28.3 ms` (`0.00020`)
- Browser WASM 4-thread latency (`int8`, dynamic sequence length): `894.5 ms` p50 / `952.8 ms` p95 (`mean |Δp| = 0.00072`)

Metric reports are published in the code repository under
[`docs/`](__GITHUB_URL__/tree/main/docs).

## Training Data & Licensing

- **Weights: MIT**, matching the base model [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small) (MIT).
- **Training labels** come from the BilibiliSponsorBlock / SponsorBlock segment databases, which are
  licensed **CC BY-NC-SA 4.0** (non-commercial, share-alike, attribution required). If you need
  commercial use rights, obtain permission from the upstream projects.
- **Subtitle text is not redistributed** here or in the companion dataset; transcripts were fetched
  from Bilibili for training and remain the property of their respective uploaders.

## Limitations

- Trained on Chinese-language Bilibili subtitles (`bili_cc` official/AI tracks and
  `faster-whisper large-v3-turbo` transcripts). Accuracy is lower on `whisper` transcripts
  (`Span F1@0.5` `0.9087` vs `0.9323` on `bili_cc`).
- Sponsor segments are defined by crowd-sourced annotations; the model inherits their noise and
  their definition of "sponsor".
- Not a moderation or legal-compliance tool. Do not use it to make claims about individual creators.
"""

DATASET_CARD_TEMPLATE = """---
license: cc-by-nc-sa-4.0
task_categories:
- token-classification
language:
- zh
tags:
- sponsor-detection
- bilibili
- subtitles
- token-classification
---

# BSB Subtitle Sponsor Detector

**Labels-only dataset** — sponsor-segment annotations for Bilibili videos, aligned to subtitle
cue timings and split by uploader/video into train / val / test.

## Links

| | |
| --- | --- |
| **Code, training & evaluation pipeline** | [__GITHUB_URL__](__GITHUB_URL__) |
| **Model weights (ONNX)** | [__HF_MODEL_URL__](__HF_MODEL_URL__) |

**This dataset contains no subtitle text.** Only video identifiers, cue timings and sponsor
segment annotations are published. The transcripts are third-party copyrighted material that we
have no license to redistribute, so the text side must be rebuilt locally.

## Contents

| Split | Videos |
| --- | ---: |
| `train` | __TRAIN__ |
| `val` | __VAL__ |
| `test` | __TEST__ |

Each line of `data/{split}.jsonl.gz` is one video:

```json
{
  "videoID": "BV1Pq5r6FEs8",
  "cid": "38368642744",
  "duration": 486.0,
  "split": "train",
  "source": "bili_cc",
  "sub_lan": "ai-zh",
  "label_tier": "v1",
  "cues": [{"from": 1.1, "to": 4.36}],
  "positives": [{"start": 267.296, "end": 322.335, "category": "sponsor"}]
}
```

- `source`: `bili_cc` (Bilibili CC/AI subtitle track) or `whisper` (local `faster-whisper large-v3-turbo` transcript).
- `label_tier`: annotation quality tier (`v1`, `v0_hv`, `clean_v1`, `clean_v0_hv`); `clean_*` videos have no positives.
- `cues`: subtitle cue timings only — `text` is intentionally absent.
- `positives`: sponsor segments in seconds, aligned to the cue timeline.

## Rebuilding the subtitle text

```bash
pip install -e ".[scrape]"
# Provide your own Bilibili cookie jar (Netscape format) and re-fetch the CC tracks:
python -m bsb_detector.data.fetch_pipeline --cookies /path/to/cookies.txt
```

Fetched cue text can then be joined to these labels by `videoID` + cue index/timing. Because
Bilibili subtitle tracks change over time, expect small timing drift versus the published cues.

## Licensing & Attribution

- **Annotations: CC BY-NC-SA 4.0**, inherited from the upstream segment databases.
  Attribution: segment data from [SponsorBlock](https://sponsor.ajay.app/) and
  [BilibiliSponsorBlock](https://github.com/hanydd/BilibiliSponsorBlock), licensed under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- **Non-commercial only.** If you need commercial use rights, obtain permission from the upstream projects.
- Share-alike: derivative datasets must be released under CC BY-NC-SA 4.0 or a compatible license.
- Subtitle transcripts are **not** included and are **not** licensed by this dataset; they remain
  the property of their respective uploaders.
- No user cookies, credentials or local environment metadata are included.
"""


def _render(template: str, **extra: str) -> str:
    """Fill the cross-link placeholders (and any extra ``__KEY__`` slots) in a card template."""
    out = (
        template.replace("__GITHUB_URL__", GITHUB_URL)
        .replace("__HF_REPO_ID__", HF_REPO_ID)
        .replace("__HF_MODEL_URL__", HF_MODEL_URL)
        .replace("__HF_DATASET_URL__", HF_DATASET_URL)
    )
    for key, value in extra.items():
        out = out.replace(f"__{key}__", value)
    return out


def stage_model(
    export_dir: Path,
    out_dir: Path,
    include_int8: bool,
    include_fp16: bool,
    include_fp32: bool,
) -> None:
    onnx_src = export_dir / "onnx"
    onnx_dst = out_dir / "onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_dst.mkdir(parents=True, exist_ok=True)

    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "postprocess.json"):
        src = export_dir / name
        if not src.exists():
            raise FileNotFoundError(f"Missing required export metadata file: {src}")
        shutil.copy2(src, out_dir / name)

    variants = ["model_q4f16"]
    if include_int8:
        variants.append("model_int8")
    if include_fp16:
        variants.append("model_fp16")
    if include_fp32:
        variants.append("model")

    for stem in variants:
        for suffix in (".onnx", ".onnx_data"):
            src = onnx_src / f"{stem}{suffix}"
            if src.exists():
                shutil.copy2(src, onnx_dst / src.name)
            elif stem == "model_q4f16":
                raise FileNotFoundError(f"Missing required quantized ONNX artifact: {src}")

    (out_dir / "README.md").write_text(_render(MODEL_CARD_TEMPLATE), encoding="utf-8")
    print(f"Staged HF model bundle at {out_dir}")


def _sanitize_record(rec: dict[str, Any], split_name: str) -> dict[str, Any]:
    """Strip a raw cue record down to publishable labels.

    Subtitle text is dropped on purpose: cue timings are kept so the text side can be
    rebuilt locally, but no transcript content is copied into the release bundle.
    """
    return {
        "videoID": rec["videoID"],
        "cid": rec.get("cid"),
        "duration": rec.get("duration"),
        "split": split_name,
        "source": rec.get("source"),
        "sub_lan": rec.get("sub_lan"),
        "label_tier": rec.get("label_tier"),
        "cues": [
            {"from": float(c["from"]), "to": float(c["to"])}
            for c in rec.get("cues", [])
        ],
        "positives": [
            {"start": float(p[0]), "end": float(p[1]), "category": str(p[2]) if len(p) > 2 else "sponsor"}
            for p in rec.get("positives", [])
        ],
    }


def stage_dataset(raw_path: Path, splits_path: Path, out_dir: Path) -> None:
    """Write labels-only ``data/{split}.jsonl.gz`` from ``cues.jsonl`` + ``splits.json``."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw cue file: {raw_path}")
    if not splits_path.exists():
        raise FileNotFoundError(f"Missing splits file: {splits_path}")

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    split_of = {vid: sp for sp in SPLITS for vid in splits[sp]}
    expected = {sp: len(splits[sp]) for sp in SPLITS}

    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {sp: 0 for sp in SPLITS}
    seen: set[str] = set()
    handles: dict[str, TextIO] = {}
    try:
        for sp in SPLITS:
            handles[sp] = gzip.open(data_dir / f"{sp}.jsonl.gz", "wt", encoding="utf-8")
        with raw_path.open("r", encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                rec = json.loads(line)
                vid = rec["videoID"]
                if vid in seen or vid not in split_of:
                    continue
                seen.add(vid)
                sp = split_of[vid]
                handles[sp].write(json.dumps(_sanitize_record(rec, sp), ensure_ascii=False) + "\n")
                counts[sp] += 1
    finally:
        for handle in handles.values():
            handle.close()

    missing = {sp: expected[sp] - counts[sp] for sp in SPLITS if expected[sp] != counts[sp]}
    if missing:
        raise RuntimeError(
            f"Split coverage mismatch (expected vs written): {missing}. "
            "Refusing to stage an incomplete dataset."
        )

    card = _render(
        DATASET_CARD_TEMPLATE,
        TRAIN=f"{counts['train']:,}",
        VAL=f"{counts['val']:,}",
        TEST=f"{counts['test']:,}",
    )
    (out_dir / "README.md").write_text(card, encoding="utf-8")
    print(f"Staged HF dataset bundle at {out_dir} with counts={counts}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage clean Hugging Face release directories locally.")
    p.add_argument("--export-dir", type=Path, default=REPO_ROOT / "export")
    p.add_argument("--model-out", type=Path, default=REPO_ROOT / "dist" / "hf-model")
    p.add_argument("--no-int8", action="store_true", help="Exclude WASM-compatible model_int8.onnx")
    p.add_argument("--include-fp16", action="store_true")
    p.add_argument("--include-fp32", action="store_true")
    p.add_argument("--build-dataset", action="store_true")
    p.add_argument("--raw", type=Path, default=REPO_ROOT / "data" / "raw" / "cues.jsonl")
    p.add_argument("--splits", type=Path, default=REPO_ROOT / "data" / "splits.json")
    p.add_argument("--dataset-out", type=Path, default=REPO_ROOT / "dist" / "hf-dataset")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.export_dir.exists():
        stage_model(args.export_dir, args.model_out, not args.no_int8, args.include_fp16, args.include_fp32)
    else:
        print(f"Skip model staging: export dir not found at {args.export_dir}")
    if args.build_dataset:
        stage_dataset(args.raw, args.splits, args.dataset_out)


if __name__ == "__main__":
    main()
