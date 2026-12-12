"""Bilibili official subtitle (wbi/v2) + pipelined yt-dlp/whisper-base fallback scraper."""
import argparse
import ctypes
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np

from bsb_detector.data.bili_client import BiliClient

REPO_ROOT = Path(__file__).resolve().parents[3]
PUNCT_SPLIT_RE = re.compile(r"(?<=[，。？！,.?!])")
ANCHOR_BVID = "BV15m42137cL"
ANCHOR_CID = "1627054936"


def preload_cu12_libs():
    try:
        import nvidia.cublas
        import nvidia.cudnn
    except ImportError:
        return
    cublas_dir = Path(list(nvidia.cublas.__path__)[0]) / "lib"
    cudnn_dir = Path(list(nvidia.cudnn.__path__)[0]) / "lib"
    for pat in ("libcublasLt.so.12*", "libcublas.so.12*", "libcudnn*.so.9*"):
        for d in (cublas_dir, cudnn_dir):
            for p in sorted(d.glob(pat)):
                if p.is_file():
                    try:
                        ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass


def decode_16k_mono(path: str) -> np.ndarray:
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
    chunks = []
    with av.open(path, mode="r") as container:
        if not container.streams.audio:
            return np.zeros(0, dtype=np.float32)
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, dtype=np.float32)


def pick_subtitle_track(subs: list[dict]) -> dict | None:
    for s in subs:
        if s.get("lan") in ("zh-CN", "zh-Hans") and s.get("type") == 0:
            return s
    for s in subs:
        if s.get("lan") == "ai-zh":
            return s
    return None


def is_subtitle_complete(body: list[dict], duration: float) -> tuple[bool, float]:
    if len(body) < 5:
        return False, 0.0
    last_to = float(body[-1].get("to", 0.0) or 0.0)
    cov = last_to / max(duration, 1.0)
    if cov < 0.65 and (duration - last_to) > 60.0:
        return False, cov
    return True, cov


def clean_cues_bili(body: list[dict]) -> list[dict]:
    cues = []
    for item in body:
        txt = str(item.get("content", "")).strip()
        if not txt:
            continue
        f_t = round(float(item.get("from", 0.0)), 3)
        t_t = round(float(item.get("to", f_t)), 3)
        if t_t <= f_t:
            t_t = round(f_t + 0.1, 3)
        cues.append({"from": f_t, "to": t_t, "text": txt})
    return cues


def normalize_whisper_segments(segments) -> list[dict]:
    cues = []
    for s in segments:
        txt = s.text.strip()
        if not txt:
            continue
        st, en = float(s.start), float(s.end)
        if en <= st:
            en = st + 0.1
        if (en - st) > 15.0 and len(txt) <= 15:
            st = max(st, en - 4.0)
        if (en - st) > 10.0:
            parts = [p.strip() for p in PUNCT_SPLIT_RE.split(txt) if p.strip()]
            if len(parts) > 1:
                total_ch = sum(len(p) for p in parts)
                cur = st
                for i, p in enumerate(parts):
                    dur_p = (en - st) * (len(p) / total_ch)
                    nxt = en if i == len(parts) - 1 else cur + dur_p
                    cues.append({"from": round(cur, 3), "to": round(nxt, 3), "text": p})
                    cur = nxt
                continue
        cues.append({"from": round(st, 3), "to": round(en, 3), "text": txt})
    return cues


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build_batch(cand_dir: Path, pos_target: int, clean_ratio: float) -> list[dict]:
    pos_v1 = load_jsonl(cand_dir / "pos_v1.jsonl")
    pos_v0 = load_jsonl(cand_dir / "pos_v0_hv.jsonl")
    clean_v1 = load_jsonl(cand_dir / "clean_v1.jsonl")
    clean_v0 = load_jsonl(cand_dir / "clean_v0_hv.jsonl")

    pos = pos_v1[:pos_target]
    if len(pos) < pos_target:
        pos = pos + pos_v0[: pos_target - len(pos)]
    clean_target = int(round(len(pos) * clean_ratio / (1.0 - clean_ratio)))
    clean = (clean_v1 + clean_v0)[:clean_target]

    merged, pi, ci = [], 0, 0
    while pi < len(pos) or ci < len(clean):
        for _ in range(3):
            if pi < len(pos):
                merged.append(pos[pi])
                pi += 1
        if ci < len(clean):
            merged.append(clean[ci])
            ci += 1
    return merged


class WhisperWorker:
    def __init__(self):
        self.model = None
        self.batched = None

    def _ensure_model(self):
        if self.model is None:
            preload_cu12_libs()
            from faster_whisper import BatchedInferencePipeline, WhisperModel
            self.model = WhisperModel("base", device="cuda", compute_type="float16")
            self.batched = BatchedInferencePipeline(model=self.model)

    def transcribe_file(self, audio_path: Path) -> tuple[list[dict], dict]:
        audio = decode_16k_mono(str(audio_path))
        audio_sec = len(audio) / 16000.0
        if audio_sec < 5.0:
            raise RuntimeError(f"decoded audio too short ({audio_sec:.1f}s)")
        self._ensure_model()
        t0 = time.time()
        segments, _ = self.batched.transcribe(audio, language="zh", batch_size=16, beam_size=1, without_timestamps=False)
        cues = normalize_whisper_segments(segments)
        return cues, {"whisper_s": round(time.time() - t0, 2), "audio_s": round(audio_sec, 1)}


def download_audio(bvid: str, page_num: int | None, tmp_dir: Path, cookie_path: Path) -> tuple[Path, float]:
    url = f"https://www.bilibili.com/video/{bvid}" + (f"?p={page_num}" if page_num and page_num > 1 else "")
    cmd = [
        "yt-dlp", "--cookies", str(cookie_path),
        "-f", "worstaudio[ext=m4a]/worstaudio/bestaudio[ext=m4a]/bestaudio",
        "--no-warnings", "-q", "-o", str(tmp_dir / "audio.%(ext)s"), url,
    ]
    cmd.extend(["--yes-playlist", "--playlist-items", str(page_num)] if page_num and page_num > 1 else ["--no-playlist"])
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f"yt-dlp rc={res.returncode}: {res.stderr.strip()[-200:]}")
    files = list(tmp_dir.glob("audio.*"))
    if not files:
        raise RuntimeError("yt-dlp produced no file")
    return files[0], round(time.time() - t0, 2)


def anchor_has_subtitles(client: BiliClient) -> bool:
    try:
        pw = client.get_player_wbi(ANCHOR_BVID, ANCHOR_CID)
        data = pw.get("data") or {}
        if data.get("login_mid", 0) == 0 or data.get("need_login_subtitle"):
            return False
        subs = (data.get("subtitle") or {}).get("subtitles") or []
        return any(s.get("lan") in ("ai-zh", "zh-CN", "zh-Hans") for s in subs)
    except Exception:
        return False


def wait_for_subtitle_service(client: BiliClient, stats: dict, stats_lock: threading.Lock):
    with stats_lock:
        stats["throttle_pauses"] = stats.get("throttle_pauses", 0) + 1
    for wait_s in (60, 120, 180, 300, 600):
        print(f"[GUARD] Anchor lost subtitles, sleeping {wait_s}s...", flush=True)
        time.sleep(wait_s)
        if anchor_has_subtitles(client):
            print("[GUARD] Subtitle service recovered.", flush=True)
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cookies", default=str(REPO_ROOT / "www.bilibili.com_cookies.txt"))
    ap.add_argument("--cand-dir", default=str(REPO_ROOT / "data/candidates"))
    ap.add_argument("--out", default=str(REPO_ROOT / "data/raw/cues.jsonl"))
    ap.add_argument("--err-log", default=str(REPO_ROOT / "data/raw/errors.jsonl"))
    ap.add_argument("--pos-target", type=int, default=11000)
    ap.add_argument("--clean-ratio", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-interval", type=float, default=1.1)
    args = ap.parse_args()

    cookie_path = Path(args.cookies)
    out_path, err_path = Path(args.out), Path(args.err_log)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_vids = set()
    for p in (out_path, err_path):
        if p.exists():
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        done_vids.add(json.loads(line)["videoID"])

    items = build_batch(Path(args.cand_dir), args.pos_target, args.clean_ratio)
    if args.limit > 0:
        items = items[: args.limit]
    todo = [x for x in items if x["videoID"] not in done_vids]
    print(f"Target={len(items)}, already_done={len(done_vids)}, remaining={len(todo)}", flush=True)

    client = BiliClient(cookie_path, min_interval=args.min_interval)
    if not client.check_login().get("isLogin"):
        raise SystemExit("Cookie not logged in!")

    worker = WhisperWorker()
    write_lock, stats_lock = threading.Lock(), threading.Lock()
    sem = threading.BoundedSemaphore(4)
    executor = ThreadPoolExecutor(max_workers=1)
    stats = {"attempted": 0, "bili_cc_ok": 0, "whisper_ok": 0, "failed": 0, "throttle_pauses": 0}
    t_start = time.time()
    fout, ferr = out_path.open("a", encoding="utf-8"), err_path.open("a", encoding="utf-8")

    def write_ok(rec: dict):
        with write_lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    def write_err(vid: str, cid: str, msg: str):
        with stats_lock:
            stats["failed"] += 1
        with write_lock:
            ferr.write(json.dumps({"videoID": vid, "cid": cid, "error": msg}, ensure_ascii=False) + "\n")
            ferr.flush()

    def run_whisper_task(item: dict, dur: float, td: Path, audio_path: Path):
        try:
            cues, _ = worker.transcribe_file(audio_path)
            if len(cues) < 3:
                raise RuntimeError("whisper_too_few_cues")
            with stats_lock:
                stats["whisper_ok"] += 1
            write_ok({
                "videoID": item["videoID"], "cid": item["cid"], "duration": dur,
                "source": "whisper", "sub_lan": "whisper-base",
                "label_tier": item["label_tier"], "cues": cues, "positives": item["positives"],
            })
        except Exception as e:
            write_err(item["videoID"], item["cid"], str(e)[:120])
        finally:
            shutil.rmtree(td, ignore_errors=True)
            sem.release()

    futures, consec_no_sub = [], 0
    try:
        for idx, item in enumerate(todo, 1):
            vid, cid, dur = item["videoID"], item["cid"], float(item["duration"])
            with stats_lock:
                stats["attempted"] += 1
            cues, sub_lan = None, None
            try:
                pw = client.get_player_wbi(vid, cid)
                pcode = pw.get("code", -1)
                if pcode != 0:
                    vw = client.get_view(vid)
                    if vw.get("code") != 0:
                        raise RuntimeError(f"view_code_{vw.get('code')}")
                    vdata = vw["data"]
                    dur = float(vdata.get("duration") or dur)
                    pages = vdata.get("pages") or []
                    if pages and not any(str(p.get("cid")) == str(cid) for p in pages):
                        raise RuntimeError("cid_mismatch_on_view")
                    pw = client.get_player_wbi(vid, cid)
                    pcode = pw.get("code", -1)

                pdata = pw.get("data") or {}
                if pcode == 0 and (pdata.get("login_mid", 0) == 0 or pdata.get("need_login_subtitle")):
                    wait_for_subtitle_service(client, stats, stats_lock)
                    pw = client.get_player_wbi(vid, cid)
                    pdata = pw.get("data") or {}
                    pcode = pw.get("code", -1)

                if pcode == 0:
                    subs = (pdata.get("subtitle") or {}).get("subtitles") or []
                    track = pick_subtitle_track(subs)
                    if track is None:
                        consec_no_sub += 1
                        if consec_no_sub >= 5:
                            if not anchor_has_subtitles(client):
                                wait_for_subtitle_service(client, stats, stats_lock)
                                pw = client.get_player_wbi(vid, cid)
                                track = pick_subtitle_track(((pw.get("data") or {}).get("subtitle") or {}).get("subtitles") or [])
                            consec_no_sub = 0
                    else:
                        consec_no_sub = 0
                    if track and str(cid) in track.get("subtitle_url", ""):
                        sj = client.fetch_subtitle_json(track["subtitle_url"])
                        body = sj.get("body") or []
                        ok_cov, _ = is_subtitle_complete(body, dur)
                        if ok_cov:
                            cand = clean_cues_bili(body)
                            if len(cand) >= 5:
                                cues, sub_lan = cand, track.get("lan")

                if cues is not None:
                    with stats_lock:
                        stats["bili_cc_ok"] += 1
                    write_ok({
                        "videoID": vid, "cid": cid, "duration": dur,
                        "source": "bili_cc", "sub_lan": sub_lan,
                        "label_tier": item["label_tier"], "cues": cues, "positives": item["positives"],
                    })
                else:
                    vw = client.get_view(vid)
                    if vw.get("code") != 0:
                        raise RuntimeError(f"view_code_{vw.get('code')}")
                    vdata = vw["data"]
                    dur = float(vdata.get("duration") or dur)
                    pages = vdata.get("pages") or []
                    page_num = next((int(p.get("page", 1)) for p in pages if str(p.get("cid")) == str(cid)), None)
                    if pages and page_num is None:
                        raise RuntimeError("cid_missing_in_pages")
                    td = Path(tempfile.mkdtemp(prefix="bili_asr_"))
                    try:
                        audio_path, _ = download_audio(vid, page_num, td, cookie_path)
                        client.mark_external_burst(2.0)
                    except Exception:
                        client.mark_external_burst(2.0)
                        shutil.rmtree(td, ignore_errors=True)
                        raise
                    sem.acquire()
                    futures.append(executor.submit(run_whisper_task, item, dur, td, audio_path))
            except Exception as e:
                write_err(vid, cid, str(e)[:120])

            if idx % 50 == 0 or idx == len(todo):
                print(f"[{idx}/{len(todo)} | {time.time()-t_start:.0f}s] bili_cc={stats['bili_cc_ok']} whisper={stats['whisper_ok']} failed={stats['failed']}", flush=True)

        for fut in futures:
            fut.result()
    finally:
        executor.shutdown(wait=True)
        fout.close()
        ferr.close()
        client.close()


if __name__ == "__main__":
    main()
