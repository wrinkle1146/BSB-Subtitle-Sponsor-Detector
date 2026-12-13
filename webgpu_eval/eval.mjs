import * as T from '@huggingface/transformers';

const S = { status: 'running', log: [], results: null };
window.__PROBE__ = S;
const log = (m) => {
  const t = ((Date.now() - S.started) / 1000) | 0;
  S.log.push(`[${t}s] ${m}`);
  document.getElementById('out').textContent = S.log.slice(-14).join('\n');
};

const f16 = (h) => {
  const s = (h & 0x8000) >> 15, e = (h & 0x7c00) >> 10, m = h & 0x03ff;
  if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
  if (e === 31) return m ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + m / 1024);
};

async function evalVariant(modelPath, dtype, device, dynamicLen, bundle) {
  log(`loading ${modelPath} (${dtype}, ${device}, dynamic=${dynamicLen})…`);
  const t0 = performance.now();
  const model = await T.AutoModelForTokenClassification.from_pretrained(modelPath, { dtype, device });
  const loadSeconds = +((performance.now() - t0) / 1000).toFixed(2);
  log(`${dtype} loaded in ${loadSeconds}s; running ${bundle.windows.length} windows…`);

  const times = [];
  const winProbs = {};
  let sumAbsProbDiff = 0;
  let maxAbsProbDiff = 0;
  let totalValid = 0;
  let nans = 0;

  for (let wi = 0; wi < bundle.windows.length; wi++) {
    const w = bundle.windows[wi];
    const seqLen = dynamicLen ? w.vlen : 1024;
    const idsArr = dynamicLen ? w.input_ids.slice(0, w.vlen) : w.input_ids;
    const amArr = dynamicLen ? w.attention_mask.slice(0, w.vlen) : w.attention_mask;
    const it = new T.Tensor('int64', BigInt64Array.from(idsArr.map(BigInt)), [1, seqLen]);
    const am = new T.Tensor('int64', BigInt64Array.from(amArr.map(BigInt)), [1, seqLen]);
    const t = performance.now();
    const out = await model({ input_ids: it, attention_mask: am });
    const lg = out.logits;
    const isF16 = lg.data instanceof Uint16Array;
    const p1Arr = new Array(w.vlen);
    for (let i = 0; i < w.vlen; i++) {
      const z0 = isF16 ? f16(lg.data[i * 2]) : Number(lg.data[i * 2]);
      const z1 = isF16 ? f16(lg.data[i * 2 + 1]) : Number(lg.data[i * 2 + 1]);
      if (Number.isNaN(z0) || Number.isNaN(z1)) {
        nans++;
        p1Arr[i] = 0;
        continue;
      }
      const mx = Math.max(z0, z1);
      const e0 = Math.exp(z0 - mx), e1 = Math.exp(z1 - mx);
      const p1 = e1 / (e0 + e1);
      p1Arr[i] = +p1.toFixed(5);
      const d = Math.abs(p1 - w.pt_p1[i]);
      sumAbsProbDiff += d;
      if (d > maxAbsProbDiff) maxAbsProbDiff = d;
      totalValid++;
    }
    const dt = performance.now() - t;
    if (wi > 0) times.push(dt);
    winProbs[w.win_idx] = p1Arr;
    if ((wi + 1) % 30 === 0 || wi + 1 === bundle.windows.length) {
      log(`${dtype}: ${wi + 1}/${bundle.windows.length} last=${dt.toFixed(1)}ms`);
    }
  }

  const sorted = [...times].sort((a, b) => a - b);
  const p50 = sorted[(sorted.length * 0.5) | 0];
  const p95 = sorted[(sorted.length * 0.95) | 0];
  const mean = sorted.reduce((a, b) => a + b, 0) / sorted.length;
  try { await model.dispose(); } catch {}

  return {
    dtype,
    loadSeconds,
    n_windows: bundle.windows.length,
    latency_ms: {
      p50: +p50.toFixed(1),
      p95: +p95.toFixed(1),
      mean: +mean.toFixed(1),
      min: +sorted[0].toFixed(1),
      max: +sorted[sorted.length - 1].toFixed(1),
    },
    prob_diff_vs_pt: {
      mean_abs: +(sumAbsProbDiff / Math.max(1, totalValid)).toFixed(5),
      max_abs: +maxAbsProbDiff.toFixed(5),
      nans,
    },
    win_probs: winProbs,
  };
}

async function main() {
  S.started = Date.now();
  try {
    T.env.allowLocalModels = true;
    T.env.localModelPath = '/';
    T.env.allowRemoteModels = false;
    T.env.useBrowserCache = false;
    T.env.backends.onnx.wasm.wasmPaths = '/webgpu_eval/ort130/';

    const params = new URLSearchParams(location.search);
    const modelPath = params.get('model') || 'export';
    const bundlePath = params.get('bundle') || './test50.json';
    const gpu = await navigator.gpu?.requestAdapter().catch(() => null);
    log(`adapter: ${gpu?.info?.vendor} ${gpu?.info?.architecture}`);
    const bundle = await (await fetch(bundlePath)).json();
    log(`loaded ${bundlePath}: ${bundle.videos.length} videos, ${bundle.windows.length} windows`);

    const device = params.get('device') || 'webgpu';
    const dynamicLen = params.get('dynamic') === '1';
    if (device === 'wasm') {
      const threads = Number(params.get('threads') || Math.min(4, navigator.hardwareConcurrency || 4));
      T.env.backends.onnx.wasm.numThreads = crossOriginIsolated ? threads : 1;
      log(`wasm threads=${T.env.backends.onnx.wasm.numThreads} (crossOriginIsolated=${crossOriginIsolated})`);
    }
    const dtypes = (params.get('dtypes') || 'q4f16,fp16').split(',').map((s) => s.trim()).filter(Boolean);
    const variants = {};
    for (const dt of dtypes) {
      try {
        variants[dt] = await evalVariant(modelPath, dt, device, dynamicLen, bundle);
      } catch (e) {
        variants[dt] = { fatal: String(e?.message || e) };
        log(`${dt} FAILED: ${variants[dt].fatal}`);
      }
    }

    S.results = { adapter: gpu?.info ?? null, n_videos: bundle.videos.length, n_windows: bundle.windows.length, variants };
    S.status = 'done';
    log('ALL DONE');
  } catch (e) {
    S.results = { fatal: String(e?.message || e) };
    S.status = 'fatal';
    log(`FATAL: ${S.results.fatal}`);
  }
  document.title = 'MMBERT_' + S.status.toUpperCase();
}
main();
