# BSB Subtitle Sponsor Detector (`mmBERT-base`)

In-browser sponsor segment detector for Bilibili video subtitles, powered by fine-tuned [`jhu-clsp/mmBERT-base`](https://huggingface.co/jhu-clsp/mmBERT-base) (0.31B bidirectional ModernBERT encoder) and hybrid quantized ONNX (`232.3 MB`) running on WebGPU via `@huggingface/transformers`.

| | |
| --- | --- |
| **Model weights** (ONNX, MIT) | <https://huggingface.co/wrinkle1146/BSB-Subtitle-Sponsor-Detector> |
| **Labels dataset** (CC BY-NC-SA 4.0, no subtitle text) | <https://huggingface.co/datasets/wrinkle1146/BSB-Subtitle-Sponsor-Detector> |
| **Base model** | <https://huggingface.co/jhu-clsp/mmBERT-base> |

## Benchmark Summary (1,363 Held-Out Test Videos)

Evaluated with sliding windows (`window_size=1024`, `overlap=128`), `bidirectional_max_margin` stitching, cue-level mean probability aggregation, `merge_gap=2.0s`, and `min_duration=5.0s`:

| Metric | `@thr = 0.90` (Recommended) | `@thr = 0.85` (Balanced) | `@thr = 0.95` (Conservative) |
| --- | ---: | ---: | ---: |
| **Cue F1** | `0.9365` | — | — |
| **Span F1 @ IoU 0.50 (All)** | `0.8073` | `0.8128` | `0.8055` |
| **Span F1 @ IoU 0.50 (`bili_cc`)** | `0.8607` | — | `0.8612` |
| **Span F1 @ IoU 0.50 (`whisper`)** | `0.6555` | — | — |
| **Span F1 @ IoU 0.75 (All / `bili_cc`)** | `0.7142` / `0.8019` | — | — |
| **Boundary MAE** | `2.88 s` (`2.25 s` on `bili_cc`) | — | — |
| **Clean-Video False Positive Rate** | `1.27%` (`4 / 314`) | `1.59%` (`5 / 314`) | `0.96%` (`3 / 314`) |

### Chrome Browser Runtimes (50-Video Acceptance)

| Variant / Backend | Artifact Size | Load Time | Latency (`p50 / p95`) | Mean `\|Δp\|` vs PyTorch | Cue / Span F1@0.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `q4f16` · WebGPU (RTX 5070 Ti, `seq=1024`) | `232.3 MB` | `2.07 s` | `43.9 / 45.9 ms` | `0.00165` | `0.9645 / 0.8101` |
| `fp16` · WebGPU (RTX 5070 Ti, `seq=1024`) | `615.8 MB` | `3.20 s` | `44.5 / 46.1 ms` | `0.00060` | `0.9669 / 0.8101` |
| `int8` · WASM 4-thread SIMD (`COOP/COEP`, dynamic `vlen`) | `367.6 MB` | `2.45 s` | `1,899 / 2,021 ms` | `0.00348` | `0.9637 / 0.8000` |

> - Pure 4-bit RTN quantization of ModernBERT's 110M GeGLU/Wqkv backbone severely degrades accuracy (`Cue F1 = 0.011`). For WebGPU (`q4f16`), compressing only `tok_embeddings` (`Gather`) to 4-bit and keeping backbone `MatMul`s in 8-bit `MatMulNBits` cuts size to `232.3 MB` with negligible drift.
> - Because ORT WASM lacks `GatherBlockQuantized`, `model_int8.onnx` uses standard `ai.onnx` `DynamicQuantizeLinear` + `MatMulInteger` (`QUInt8`, per-channel) while keeping GeGLU `mlp/Wo` projections and `classifier` in `fp32` (preventing outlier collapse: `Span F1@0.5` `0.8000` vs `0.7632` for a uniform-int8 variant — that ablation run is not published in this repository; `0/15` clean FP).

---

## Repository Layout

```text
.
├── configs/
│   ├── postprocess.json           # Canonical windowing, stitching & threshold contract
│   └── train.yaml                 # mmBERT-base full-FT hyperparameters
├── scripts/
│   └── prepare_hf_release.py      # Stage Hugging Face Model / Dataset Hub uploads locally
├── src/bsb_detector/
│   ├── data/
│   │   ├── bili_client.py         # Bilibili CC / audio fetcher (optional cookie support)
│   │   ├── select_candidates.py   # Candidate filtering & stratification
│   │   ├── fetch_pipeline.py      # Subtitle acquisition (Bilibili CC + Faster-Whisper fallback)
│   │   ├── build_splits.py        # Leakage-free uploader/video train/val/test split
│   │   └── prepare_windows.py     # Sliding-window tokenizer packer -> data/packed/
│   ├── model/
│   │   ├── postprocess.py         # Bidirectional max-margin stitching & span evaluation
│   │   ├── train.py               # Full-parameter bf16 training on mmBERT-base
│   │   └── evaluate.py            # Validation/test sweep, source buckets & FP audit
│   └── export/
│       └── export_onnx.py         # Torch -> ONNX fp32 / fp16 / int8 (WASM) / hybrid q4f16 exporter
├── webgpu_eval/                   # Real Chrome WebGPU harness via @huggingface/transformers
│   ├── eval.html
│   ├── eval.mjs
│   ├── run.mjs
│   └── score.py
├── LICENSE
└── pyproject.toml
```

> `data/`, `checkpoints/`, `export/` and `webgpu_eval/ort130/` are intentionally untracked — see
> [Data & Weights](#data--weights) and [Browser evaluation](#3-onnx-export--browser-webgpu-verification).

---

## Setup & Usage

```bash
pip install -e ".[train,export]"
# Optional subtitle collection dependencies:
# pip install -e ".[scrape]"
```

### 1. Data Preparation (if rebuilding from SponsorBlock dump)

```bash
# Expected inputs (all untracked):
#   data/snapshot/extracted/*.csv   BilibiliSponsorBlock / SponsorBlock database dump
#   data/raw/cues.jsonl             fetched subtitle cues + aligned sponsor segments
#   data/splits.json                uploader/video-disjoint train/val/test video IDs
python -m bsb_detector.data.prepare_windows \
  --raw data/raw/cues.jsonl \
  --splits data/splits.json \
  --out-dir data/packed \
  --model-id jhu-clsp/mmBERT-base
```

### 2. Training & Evaluation

```bash
python -m bsb_detector.model.train --config configs/train.yaml
python -m bsb_detector.model.evaluate
```

### 3. ONNX Export & Browser WebGPU Verification

```bash
python -m bsb_detector.export.export_onnx \
  --checkpoint checkpoints/best \
  --output-dir export

cd webgpu_eval && pnpm install --frozen-lockfile && cd ..
# WebGPU evaluation (q4f16, fp16):
node webgpu_eval/run.mjs
python webgpu_eval/score.py

# WASM 4-thread evaluation (int8, dynamic sequence length):
WEBGPU_DEVICE=wasm WEBGPU_DTYPES=int8 WEBGPU_DYNAMIC=1 WEBGPU_THREADS=4 WEBGPU_OUT=wasm-int8-raw.json node webgpu_eval/run.mjs
python webgpu_eval/score.py --raw webgpu_eval/wasm-int8-raw.json --out webgpu_eval/wasm-int8-acceptance.json
```

> **Prerequisites for the browser harness**
> - Chrome/Chromium with WebGPU. `run.mjs` probes the usual per-platform install paths; override with
>   `CHROME_PATH=/path/to/chrome` if yours lives elsewhere (the harness itself is cross-platform).
> - `webgpu_eval/ort130/` (untracked) must contain the **onnxruntime-web 1.30.0** WASM binaries used for
>   the accepted `int8` run — `eval.mjs` points `wasmPaths` there. Note that `package.json` resolves
>   `onnxruntime-web@^1.31.1` for the JS bundle, so this directory is *not* created by `pnpm install`;
>   populate it with `npm pack onnxruntime-web@1.30.0` and copy `package/dist/ort-wasm-simd-threaded*.{mjs,wasm}`
>   into `webgpu_eval/ort130/`. Without it the WASM (`WEBGPU_DEVICE=wasm`) path fails to load.

### 4. Browser Inference (`@huggingface/transformers`)

```js
import { AutoTokenizer, AutoModelForTokenClassification } from '@huggingface/transformers';

const tokenizer = await AutoTokenizer.from_pretrained('wrinkle1146/BSB-Subtitle-Sponsor-Detector');
const model = await AutoModelForTokenClassification.from_pretrained('wrinkle1146/BSB-Subtitle-Sponsor-Detector', {
  dtype: 'q4f16',
  device: 'webgpu',
});

// Concatenate subtitle cues with "\n", slide 1024-token windows (overlap=128),
// stitch per-token P(sponsor) via bidirectional_max_margin, average per cue,
// and threshold at 0.90 (or 0.95 for <1% clean-video FP), then merge gap<=2s and drop <5s.
```

---

## Data & Weights

None of these are tracked in git; `scripts/prepare_hf_release.py` stages the publishable parts.

| Path | What | Where it goes |
| --- | --- | --- |
| `checkpoints/best/` | PyTorch checkpoint (615 MB) | not published — the HF model repo is ONNX-only |
| `export/` | ONNX fp32 / fp16 / int8 / q4f16 + tokenizer | Hugging Face **model** repo |
| `data/snapshot/` | BilibiliSponsorBlock / SponsorBlock DB dump (contains hashed `userID`, `userAgent`, `UUID`) | **never published** |
| `data/raw/`, `data/packed/` | subtitle cues + packed windows | **never published** (subtitle text) |
| `dist/hf-dataset/` | labels-only dataset (video IDs, cue timings, sponsor spans) | Hugging Face **dataset** repo |

### Staging the Hugging Face bundles

```bash
# Model bundle (all four ONNX variants + tokenizer + postprocess.json + model card):
python scripts/prepare_hf_release.py --include-fp16 --include-fp32

# Labels-only dataset bundle (no subtitle text):
python scripts/prepare_hf_release.py --build-dataset
```

The dataset bundle contains **no subtitle text** — only `videoID`, `cid`, `duration`, `source`,
`sub_lan`, `label_tier`, cue timings and sponsor spans. Rebuild the text side locally with
`bsb_detector.data.fetch_pipeline`, which needs your own Bilibili cookie jar in Netscape format:

```bash
python -m bsb_detector.data.fetch_pipeline --cookies /path/to/www.bilibili.com_cookies.txt
```

---

## License & Attribution

- **Code** — MIT (see [`LICENSE`](LICENSE)).
- **Model weights** — MIT, matching the base model [`jhu-clsp/mmBERT-base`](https://huggingface.co/jhu-clsp/mmBERT-base) (MIT). Only the ONNX exports are published; no PyTorch weights.
- **Annotations** — **CC BY-NC-SA 4.0**, inherited from the upstream segment databases. Attribution: segment data from [SponsorBlock](https://sponsor.ajay.app/) and [BilibiliSponsorBlock](https://github.com/hanydd/BilibiliSponsorBlock), licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) — non-commercial use only, and derivative datasets must be shared alike. BilibiliSponsorBlock's *code* is GPL-3.0; that is a software license and does not describe the annotation data.
- **Subtitle transcripts** — not redistributed in this repository or on Hugging Face, and not licensed by this project; they remain the property of their respective uploaders. Fetching them from Bilibili is the user's own responsibility under Bilibili's terms of service.
