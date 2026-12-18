import http from 'node:http';
import fs, { createReadStream, statSync } from 'node:fs';
import { join, extname, normalize, dirname } from 'node:path';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import { chromium } from './node_modules/playwright-core/index.mjs';

const evalDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = dirname(evalDir);
const port = Number(process.env.WEBGPU_EVAL_PORT || 18781);
const cdpPort = Number(process.env.WEBGPU_EVAL_CDP_PORT || 18782);
// Optional external endpoint (e.g. a host-side relay when Chrome runs on Windows
// while this script runs in WSL). Falls back to the local CDP port.
const cdpConnect = process.env.WEBGPU_CDP_CONNECT || `http://127.0.0.1:${cdpPort}`;

// CHROME_PATH wins; otherwise probe the usual per-platform install locations.
const CHROME_CANDIDATES = [
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Chromium.app/Contents/MacOS/Chromium',
  '/usr/bin/google-chrome',
  '/usr/bin/google-chrome-stable',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
];
const chromePath = process.env.CHROME_PATH
  || CHROME_CANDIDATES.find((p) => fs.existsSync(p));
if (!chromePath) {
  console.error('Chrome/Chromium not found. Set CHROME_PATH=/path/to/chrome');
  process.exit(1);
}

// Keep the Chrome profile OUT of the repository: it holds cookies, history and
// login data. Override with WEBGPU_PROFILE_DIR if you want a throwaway profile.
const profileDir = process.env.WEBGPU_PROFILE_DIR
  || join(homedir(), '.cache', 'bsb-detector', 'chrome-profile');
if (!/^[A-Za-z]:[\\/]/.test(profileDir)) fs.mkdirSync(profileDir, { recursive: true });
const queryParams = new URLSearchParams();
if (process.env.WEBGPU_DTYPES) queryParams.set('dtypes', process.env.WEBGPU_DTYPES);
if (process.env.WEBGPU_DEVICE) queryParams.set('device', process.env.WEBGPU_DEVICE);
if (process.env.WEBGPU_DYNAMIC) queryParams.set('dynamic', process.env.WEBGPU_DYNAMIC);
if (process.env.WEBGPU_THREADS) queryParams.set('threads', process.env.WEBGPU_THREADS);
if (process.env.WEBGPU_MODEL) queryParams.set('model', process.env.WEBGPU_MODEL);
if (process.env.WEBGPU_BUNDLE) queryParams.set('bundle', process.env.WEBGPU_BUNDLE);
const dtypesQuery = queryParams.toString() ? `?${queryParams.toString()}` : '';
const outFile = process.env.WEBGPU_OUT || 'webgpu-raw.json';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.json': 'application/json',
  '.wasm': 'application/wasm',
};

const srv = http.createServer((req, res) => {
  const urlPath = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  const p = normalize(join(repoRoot, urlPath));
  if (!p.startsWith(repoRoot)) { res.writeHead(403); res.end(); return; }
  try {
    const st = statSync(p);
    if (st.isDirectory()) { res.writeHead(403); res.end(); return; }
    res.writeHead(200, {
      'content-type': MIME[extname(p).toLowerCase()] || 'application/octet-stream',
      'cache-control': 'no-store',
      'cross-origin-opener-policy': 'same-origin',
      'cross-origin-embedder-policy': 'require-corp',
    });
    createReadStream(p).pipe(res);
  } catch {
    res.writeHead(404);
    res.end('not found');
  }
});

await new Promise((resolve) => srv.listen(port, '127.0.0.1', resolve));
const chrome = spawn(
  chromePath,
  [
    `--remote-debugging-port=${cdpPort}`,
    `--user-data-dir=${profileDir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--enable-unsafe-webgpu',
    '--window-size=1400,900',
    'about:blank',
  ],
  { stdio: 'ignore', detached: false }
);

let ok = false;
for (let i = 0; i < 60 && !ok; i++) {
  await new Promise((r) => setTimeout(r, 500));
  try { ok = (await fetch(`${cdpConnect}/json/version`)).ok; } catch {}
}
if (!ok) {
  console.error('CDP failed to start');
  try { chrome.kill(); } catch {}
  srv.close();
  process.exit(1);
}

const browser = await chromium.connectOverCDP(cdpConnect);
const context = browser.contexts()[0] ?? (await browser.newContext());
const page = await context.newPage();
const consoleMsgs = [];
page.on('console', (m) => consoleMsgs.push(`[${m.type()}] ${m.text()}`));
page.on('pageerror', (e) => consoleMsgs.push('PAGEERROR: ' + e.message));

await page.goto(`http://127.0.0.1:${port}/webgpu_eval/eval.html${dtypesQuery}`, { waitUntil: 'domcontentloaded' });
const t0 = Date.now();
let done = false;
while (Date.now() - t0 < 15 * 60 * 1000) {
  await page.waitForTimeout(5000);
  const st = await page.evaluate(() => ({
    done: !!window.__PROBE__.results,
    status: window.__PROBE__.status,
    log: window.__PROBE__.log.slice(-2),
  })).catch(() => ({ done: false, status: 'page-gone', log: [] }));
  console.log('--- ' + st.status + ' | ' + st.log.join(' ; '));
  if (st.done) { done = true; break; }
}

const results = done ? await page.evaluate(() => window.__PROBE__.results) : { timeout: true };
fs.writeFileSync(
  join(evalDir, outFile),
  JSON.stringify({ results, console: consoleMsgs.slice(-100) }, null, 2),
  'utf-8'
);
try { await browser.close(); } catch {}
try { chrome.kill(); } catch {}
srv.close();
process.exit(done && !results.fatal ? 0 : 1);
