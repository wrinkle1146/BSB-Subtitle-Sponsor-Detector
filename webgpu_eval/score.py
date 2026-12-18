"""Score Chrome WebGPU predictions on the 50-video acceptance bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from bsb_detector.model.postprocess import (  # noqa: E402
    POSTPROCESS_DEFAULTS,
    aggregate_cue_probs,
    evaluate_predictions,
    stitch_bidirectional_token_probs,
)


def score_variant(
    videos: list[dict[str, Any]],
    win_by_vid: dict[int, list[dict[str, Any]]],
    prob_lookup,
    thr: float = 0.90,
) -> dict[str, Any]:
    v_list, p_list = [], []
    for v in videos:
        wins = win_by_vid[v["vid_idx"]]
        tok_p = stitch_bidirectional_token_probs(
            [np.asarray(prob_lookup(w), dtype=np.float32) for w in wins],
            [w["start"] for w in wins],
            [w["vlen"] for w in wins],
            v["total_tokens"],
        )
        c_p = aggregate_cue_probs(tok_p, v["cue_spans"])
        v_list.append(v)
        p_list.append(c_p)
    return evaluate_predictions(
        v_list,
        p_list,
        threshold=thr,
        merge_gap=float(POSTPROCESS_DEFAULTS["merge_gap_seconds"]),
        min_dur=float(POSTPROCESS_DEFAULTS["min_duration_seconds"]),
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Score browser WebGPU/WASM predictions on test50.")
    p.add_argument("--bundle", type=Path, default=EVAL_DIR / "test50.json")
    p.add_argument("--raw", type=Path, default=EVAL_DIR / "webgpu-raw.json")
    p.add_argument("--out", type=Path, default=EVAL_DIR / "webgpu-acceptance.json")
    args = p.parse_args()

    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    raw = json.loads(args.raw.read_text(encoding="utf-8"))

    videos = bundle["videos"]
    win_by_vid: dict[int, list[dict[str, Any]]] = {}
    for w in bundle["windows"]:
        win_by_vid.setdefault(w["vid_idx"], []).append(w)

    pt_eval = score_variant(videos, win_by_vid, lambda w: w["pt_p1"], thr=0.90)
    summary: dict[str, Any] = {
        "n_videos": len(videos),
        "n_windows": len(bundle["windows"]),
        "pytorch_50": pt_eval,
        "webgpu_variants": {},
    }

    for dt, vdata in (raw["results"].get("variants") or {}).items():
        if "fatal" in vdata:
            summary["webgpu_variants"][dt] = vdata
            continue
        wp = vdata["win_probs"]
        ev = score_variant(videos, win_by_vid, lambda w: wp[str(w["win_idx"])], thr=0.90)
        summary["webgpu_variants"][dt] = {
            "loadSeconds": vdata["loadSeconds"],
            "latency_ms": vdata["latency_ms"],
            "prob_diff_vs_pt": vdata["prob_diff_vs_pt"],
            "eval_at_0.90": ev,
            "cue_f1_diff_pp_vs_pt": round(100 * (ev["cue_f1"] - pt_eval["cue_f1"]), 3),
            "span_f1_diff_pp_vs_pt": round(100 * (ev["span_f1_50"] - pt_eval["span_f1_50"]), 3),
        }

    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
