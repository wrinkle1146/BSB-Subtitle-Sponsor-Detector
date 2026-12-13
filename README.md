# BSB Subtitle Sponsor Detector (`mmBERT-small`)

In-browser sponsor segment detector for Bilibili video subtitles, powered by fine-tuned [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small) (0.14B bidirectional ModernBERT encoder) and hybrid quantized ONNX (`102.6 MB`) running on WebGPU or WASM via `@huggingface/transformers`.

| | |
| --- | --- |
| **Model weights** (ONNX, MIT) | <https://huggingface.co/wrinkle1146/BSB-Subtitle-Sponsor-Detector> |
| **Labels dataset** (CC BY-NC-SA 4.0, no subtitle text) | <https://huggingface.co/datasets/wrinkle1146/BSB-Subtitle-Sponsor-Detector> |
| **Base model** | <https://huggingface.co/jhu-clsp/mmBERT-small> |

## Benchmark Summary (1,363 Held-Out Test Videos)

Evaluated with sliding windows (`window_size=1024`, `overlap=128`), `bidirectional_max_margin` stitching, cue-level mean probability aggregation, `merge_gap=2.0s`, and `min_duration=5.0s`:

| Metric | `@thr = 0.90` (Recommended) | `@thr = 0.85` (Balanced) | `@thr = 0.95` (Conservative) |
| --- | ---: | ---: | ---: |
| **Cue F1** (`P / R`) | `0.9328` (`0.9759 / 0.8933`) | `0.9359` | `0.9250` |
| **Span F1 @ IoU 0.50 (All)** | `0.8239` | `0.8268` | `0.8187` |
| **Span F1 @ IoU 0.50 (`bili_cc`)** | `0.8782` | — | `0.8748` |
| **Span F1 @ IoU 0.50 (`whisper`)** | `0.6712` | — | `0.6622` |
| **Span F1 @ IoU 0.75 (All / `bili_cc`)** | `0.7292` / `0.8170` | `0.7316` | `0.7198` / `0.8094` |
| **Boundary MAE** | `2.755 s` (`2.144 s` on `bili_cc`) | `2.749 s` | `2.995 s` |
| **Clean-Video False Positive Rate** | `0.64%` (`2 / 314`) | `0.64%` (`2 / 314`) | `0.64%` (`2 / 314`) |

> Compared against our prior [`jhu-clsp/mmBERT-base`](https://huggingface.co/jhu-clsp/mmBERT-base) baseline (`Span F1@0.5 = 0.8073`, `clean FP = 4/314`), `mmBERT-small` reduces backbone overfitting (`110M → 42M` backbone params), raises `Span F1@0.5` by **`+1.66 pp`**, halves clean-video false positives, and shrinks ONNX footprint by **~55%**.

### Chrome Browser Runtimes (50-Video Acceptance)

| Variant / Backend | Artifact Size | Load Time | Latency (`p50 / p95`) | Mean `\|Δp\|` vs PyTorch | Cue / Span F1@0.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `q4f16` · WebGPU (RTX 4070 Ti, `seq=1024`) | `102.6 MB` | `1.53 s` | `24.8 / 34.9 ms` | `0.00075` | `0.9756 / 0.8101` |
| `fp16` · WebGPU (RTX 4070 Ti, `seq=1024`) | `282.0 MB` | `2.13 s` | `23.4 / 26.7 ms` | `0.00032` | `0.9750 / 0.8101` |
| `int8` · WASM 4-thread SIMD (`COOP/COEP`, dynamic `vlen`) | `171.2 MB` | `1.63 s` | `848.3 / 1,189.5 ms` | `0.00055` | `0.9740 / 0.8101` |

> - Pure 4-bit RTN quantization of ModernBERT's GeGLU/Wqkv backbone degrades accuracy. For WebGPU (`q4f16`), compressing only `tok_embeddings` (`Gather`) to 4-bit and keeping backbone `MatMul`s in 8-bit `MatMulNBits` cuts size to `102.6 MB` (`97.8 MiB`) with minimal drift (`0.00075`).
> - Because ORT WASM lacks `GatherBlockQuantized`, `model_int8.onnx` uses standard `ai.onnx` `DynamicQuantizeLinear` + `MatMulInteger` (`QUInt8`, per-channel) while keeping GeGLU `mlp/Wo` projections and `classifier` in `fp32` (`mean |Δp| = 0.00055`, `0 / 15` clean FP, zero accuracy loss vs PyTorch).

---

## Repository Layout

```text
.
├── configs/
│   ├── postprocess.json           # Canonical windowing, stitching & threshold contract
│   └── train.yaml                 # mmBERT-small full-FT hyperparameters
├── docs/                          # Published metric JSONs backing README & HF model card
│   ├── mmbert-eval-report.json
│   ├── mmbert-train-history.json
│   ├── mmbert-wasm-int8-acceptance.json
│   └── mmbert-webgpu-acceptance.json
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
│   │   ├── train.py               # Full-parameter bf16 training on mmBERT-small
│   │   └── evaluate.py            # Validation/test sweep, source buckets & FP audit
│   └── export/
│       └── export_onnx.py         # Torch -> ONNX fp32 / fp16 / int8 (WASM) / hybrid q4f16 exporter
├── webgpu_eval/                   # Real Chrome WebGPU/WASM harness via @huggingface/transformers
│   ├── eval.html
│   ├── eval.mjs
│   ├── run.mjs
│   └── score.py
├── LICENSE
└── pyproject.toml
```

> `data/`, `checkpoints/`, `export/`, `dist/` and `webgpu_eval/ort130/` are intentionally untracked — see
> [Data & Weights](#data--weights) and [ONNX Export & Browser Evaluation](#3-onnx-export--browser-webgpu-verification).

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
  --model-id jhu-clsp/mmBERT-small
```

### 2. Training & Evaluation

```bash
python -m bsb_detector.model.train --config configs/train.yaml --eval-every-steps 577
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
// and threshold at 0.90 (or 0.95 conservatively), then merge gap<=2s and drop <5s.
```

---

## Data & Weights

None of these are tracked in git; `scripts/prepare_hf_release.py` stages the publishable parts.

| Path | What | Where it goes |
| --- | --- | --- |
| `checkpoints/best/` | PyTorch checkpoint (~563 MB) | not published — the HF model repo is ONNX-only |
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
- **Model weights** — MIT, matching the base model [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small) (MIT). Only the ONNX exports are published; no PyTorch weights.
- **Annotations** — **CC BY-NC-SA 4.0**, inherited from the upstream segment databases. Attribution: segment data from [SponsorBlock](https://sponsor.ajay.app/) and [BilibiliSponsorBlock](https://github.com/hanydd/BilibiliSponsorBlock), licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) — non-commercial use only, and derivative datasets must be shared alike. BilibiliSponsorBlock's *code* is GPL-3.0; that is a software license and does not describe the annotation data.
- **Subtitle transcripts** — not redistributed in this repository or on Hugging Face, and not licensed by this project; they remain the property of their respective uploaders. Fetching them from Bilibili is the user's own responsibility under Bilibili's terms of service.
