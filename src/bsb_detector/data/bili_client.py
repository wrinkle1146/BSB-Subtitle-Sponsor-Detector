"""Bilibili API client with WBI signing, Netscape cookie loading, and strict rate limiting."""
import hashlib
import http.cookiejar
import random
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

MIXIN_KEY_ENC_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
]

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com/",
    "Origin": "https://www.bilibili.com",
}


def load_cookies_dict(cookie_path: str | Path) -> dict[str, str]:
    jar = http.cookiejar.MozillaCookieJar(str(cookie_path))
    jar.load(ignore_discard=True, ignore_expires=True)
    return {c.name: c.value for c in jar if "bilibili.com" in c.domain}


def _get_mixin_key(orig: str) -> str:
    return "".join(orig[i] for i in MIXIN_KEY_ENC_TAB)[:32]


def enc_wbi(params: dict[str, Any], img_key: str, sub_key: str) -> dict[str, Any]:
    mixin_key = _get_mixin_key(img_key + sub_key)
    curr_time = round(time.time())
    signed = dict(params)
    signed["wts"] = curr_time
    signed = dict(sorted(signed.items()))
    filtered = {
        k: "".join(ch for ch in str(v) if ch not in "!'()*")
        for k, v in signed.items()
    }
    query = urlencode(filtered)
    signed["w_rid"] = hashlib.md5((query + mixin_key).encode("utf-8")).hexdigest()
    return signed


class BiliClient:
    def __init__(self, cookie_path: str | Path, min_interval: float = 1.1):
        self.cookies = load_cookies_dict(cookie_path)
        self.min_interval = min_interval
        self._last_req_ts = 0.0
        self.client = httpx.Client(
            headers=DEFAULT_HEADERS,
            cookies=self.cookies,
            timeout=20.0,
            follow_redirects=True,
        )
        self.img_key: str | None = None
        self.sub_key: str | None = None
        self.key_ts: float = 0.0

    def close(self):
        self.client.close()

    def _throttle(self):
        now = time.monotonic()
        wait = self.min_interval - (now - self._last_req_ts)
        if wait > 0:
            time.sleep(wait + random.uniform(0.02, 0.15))
        self._last_req_ts = time.monotonic()

    def mark_external_burst(self, extra_delay: float = 2.0):
        self._last_req_ts = time.monotonic() + extra_delay

    def _get_json(self, url: str, params: dict[str, Any] | None = None, max_retries: int = 4) -> dict[str, Any]:
        for attempt in range(max_retries):
            self._throttle()
            try:
                resp = self.client.get(url, params=params)
                if resp.status_code in (412, 429):
                    backoff = (2 ** attempt) * 5.0 + random.uniform(0.5, 2.0)
                    time.sleep(backoff)
                    continue
                resp.raise_for_status()
                data = resp.json()
                code = data.get("code", 0)
                if code in (-412, -352, -509):
                    backoff = (2 ** attempt) * 5.0 + random.uniform(0.5, 2.0)
                    time.sleep(backoff)
                    continue
                return data
            except httpx.HTTPError:
                if attempt == max_retries - 1:
                    raise
                time.sleep((2 ** attempt) * 2.0)
        return {"code": -999, "message": "max_retries_exceeded"}

    def ensure_wbi_keys(self) -> tuple[str, str]:
        if self.img_key and self.sub_key and (time.time() - self.key_ts < 3600):
            return self.img_key, self.sub_key
        data = self._get_json("https://api.bilibili.com/x/web-interface/nav")
        if data.get("code") != 0:
            raise RuntimeError(f"nav failed: code={data.get('code')} msg={data.get('message')}")
        wbi = data["data"]["wbi_img"]
        self.img_key = wbi["img_url"].rsplit("/", 1)[-1].split(".")[0]
        self.sub_key = wbi["sub_url"].rsplit("/", 1)[-1].split(".")[0]
        self.key_ts = time.time()
        return self.img_key, self.sub_key

    def check_login(self) -> dict[str, Any]:
        data = self._get_json("https://api.bilibili.com/x/web-interface/nav")
        d = data.get("data") or {}
        return {
            "code": data.get("code"),
            "isLogin": d.get("isLogin"),
            "mid": d.get("mid"),
            "has_wbi": bool(d.get("wbi_img")),
        }

    def get_view(self, bvid: str) -> dict[str, Any]:
        return self._get_json("https://api.bilibili.com/x/web-interface/view", {"bvid": bvid})

    def get_player_wbi(self, bvid: str, cid: str | int) -> dict[str, Any]:
        img_k, sub_k = self.ensure_wbi_keys()
        params = enc_wbi({"bvid": bvid, "cid": str(cid)}, img_k, sub_k)
        return self._get_json("https://api.bilibili.com/x/player/wbi/v2", params)

    def fetch_subtitle_json(self, subtitle_url: str) -> dict[str, Any]:
        if subtitle_url.startswith("//"):
            subtitle_url = "https:" + subtitle_url
        self._throttle()
        resp = httpx.get(subtitle_url, headers={"User-Agent": DEFAULT_HEADERS["User-Agent"]}, timeout=20.0, follow_redirects=True)
        resp.raise_for_status()
        return resp.json()
