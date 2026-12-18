"""Post-processing, bidirectional window stitching, and span evaluation."""

from __future__ import annotations

from typing import Any
import numpy as np

POSTPROCESS_DEFAULTS: dict[str, Any] = {
    "cue_aggregation": "mean",
    "threshold_target": "cue",
    "merge_gap_seconds": 6.0,
    "min_duration_seconds": 5.0,
    "window_size": 1024,
    "window_overlap": 128,
    "cue_separator": "\n",
    "stitch_policy": "bidirectional_max_margin",
    "recommended_threshold": 0.90,
    "conservative_threshold": 0.95,
    "max_span_f1_threshold": 0.85,
    "labels": {"0": "non_sponsor", "1": "sponsor"},
}


def stitch_bidirectional_token_probs(
    window_probs: list[np.ndarray] | np.ndarray,
    window_starts: list[int] | np.ndarray,
    window_valid_lens: list[int] | np.ndarray,
    total_tokens: int,
) -> np.ndarray:
    """Stitch overlapping windows by preferring tokens farthest from window edges.

    For a bidirectional encoder, tokens near the center of a window have full
    left and right context, whereas boundary tokens have truncated context on one
    side. For each covered token position ``t = start + i``, its boundary margin
    is ``min(i, valid_len - 1 - i)``; we select the prediction with the largest
    margin.
    """
    out = np.zeros(total_tokens, dtype=np.float32)
    best_margin = np.full(total_tokens, -1, dtype=np.int64)

    for probs, start, valid_len in zip(window_probs, window_starts, window_valid_lens):
        vl = int(valid_len)
        st = int(start)
        if vl <= 0 or st >= total_tokens:
            continue
        limit = min(vl, total_tokens - st)
        for i in range(limit):
            margin = i if i < (vl - 1 - i) else (vl - 1 - i)
            pos = st + i
            if margin > best_margin[pos]:
                best_margin[pos] = margin
                out[pos] = float(probs[i])
    return out


def aggregate_cue_probs(
    token_probs: np.ndarray,
    cue_spans: list[tuple[int, int]] | list[list[int]],
) -> np.ndarray:
    """Aggregate token-level probabilities to per-cue mean probabilities."""
    n_tok = len(token_probs)
    out = np.zeros(len(cue_spans), dtype=np.float32)
    for idx, (s, e) in enumerate(cue_spans):
        s_clamped = max(0, min(int(s), n_tok))
        e_clamped = max(s_clamped, min(int(e), n_tok))
        if e_clamped > s_clamped:
            out[idx] = float(np.mean(token_probs[s_clamped:e_clamped]))
    return out


def merge_and_filter_cues(
    cues: list[dict[str, Any]],
    cue_probs: np.ndarray | list[float],
    threshold: float,
    merge_gap: float = 6.0,
    min_dur: float = 5.0,
) -> list[tuple[float, float]]:
    """Threshold per-cue probabilities, merge close gaps, and drop short spans."""
    raw_segs: list[list[float]] = []
    for cue, prob in zip(cues, cue_probs):
        if float(prob) >= threshold:
            t0 = float(cue["from"])
            t1 = float(cue["to"])
            if t1 > t0:
                raw_segs.append([t0, t1])

    if not raw_segs:
        return []

    raw_segs.sort(key=lambda x: (x[0], x[1]))
    merged: list[list[float]] = [raw_segs[0]]
    for t0, t1 in raw_segs[1:]:
        if t0 - merged[-1][1] <= merge_gap:
            if t1 > merged[-1][1]:
                merged[-1][1] = t1
        else:
            merged.append([t0, t1])

    return [(s, e) for s, e in merged if (e - s) >= min_dur]


def compute_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Compute 1D temporal Intersection-over-Union of two [start, end] intervals."""
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0.0 else 0.0


def _match_spans(
    preds: list[tuple[float, float]],
    gts: list[tuple[float, float]],
    iou_threshold: float,
) -> list[tuple[int, int, float]]:
    """Greedy 1-to-1 span matching sorted by descending IoU."""
    candidates: list[tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            iou = compute_iou(p, g)
            if iou >= iou_threshold:
                candidates.append((iou, pi, gi))
    candidates.sort(key=lambda x: -x[0])

    used_p: set[int] = set()
    used_g: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for iou, pi, gi in candidates:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
            matches.append((pi, gi, iou))
    return matches


def _cue_in_positives(cue: dict[str, Any], positives: list[tuple[float, float]]) -> bool:
    c0, c1 = float(cue["from"]), float(cue["to"])
    mid = 0.5 * (c0 + c1)
    for g0, g1 in positives:
        if g0 <= mid <= g1:
            return True
        inter = max(0.0, min(c1, g1) - max(c0, g0))
        dur = max(1e-6, c1 - c0)
        if inter / dur >= 0.5:
            return True
    return False


def evaluate_predictions(
    videos: list[dict[str, Any]],
    cue_probs_list: list[np.ndarray | list[float]],
    threshold: float,
    merge_gap: float = 6.0,
    min_dur: float = 5.0,
) -> dict[str, Any]:
    """Compute cue-level, span-level (IoU@0.5/0.75), MAE, and clean-video FP metrics."""
    cue_tp = cue_fp = cue_fn = 0
    tp50 = fp50 = fn50 = 0
    tp75 = fp75 = fn75 = 0
    mae_errors: list[float] = []
    clean_total = 0
    clean_fp = 0

    for meta, cue_probs in zip(videos, cue_probs_list):
        cues = meta["cues"]
        positives = [
            (float(p[0]), float(p[1])) if not isinstance(p, dict) else (float(p["start"]), float(p["end"]))
            for p in meta.get("positives", [])
        ]

        for cue, prob in zip(cues, cue_probs):
            pred_pos = float(prob) >= threshold
            gt_pos = _cue_in_positives(cue, positives)
            if pred_pos and gt_pos:
                cue_tp += 1
            elif pred_pos and not gt_pos:
                cue_fp += 1
            elif not pred_pos and gt_pos:
                cue_fn += 1

        pred_spans = merge_and_filter_cues(cues, cue_probs, threshold, merge_gap=merge_gap, min_dur=min_dur)
        if not positives:
            clean_total += 1
            if pred_spans:
                clean_fp += 1

        m50 = _match_spans(pred_spans, positives, 0.50)
        tp50 += len(m50)
        fp50 += len(pred_spans) - len(m50)
        fn50 += len(positives) - len(m50)
        for pi, gi, _ in m50:
            mae_errors.append(abs(pred_spans[pi][0] - positives[gi][0]))
            mae_errors.append(abs(pred_spans[pi][1] - positives[gi][1]))

        m75 = _match_spans(pred_spans, positives, 0.75)
        tp75 += len(m75)
        fp75 += len(pred_spans) - len(m75)
        fn75 += len(positives) - len(m75)

    def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return p, r, f1

    cp, cr, cf1 = _prf(cue_tp, cue_fp, cue_fn)
    p50, r50, f50 = _prf(tp50, fp50, fn50)
    p75, r75, f75 = _prf(tp75, fp75, fn75)

    return {
        "threshold": round(float(threshold), 4),
        "videos": len(videos),
        "cue_precision": round(cp, 4),
        "cue_recall": round(cr, 4),
        "cue_f1": round(cf1, 4),
        "span_precision_50": round(p50, 4),
        "span_recall_50": round(r50, 4),
        "span_f1_50": round(f50, 4),
        "span_precision_75": round(p75, 4),
        "span_recall_75": round(r75, 4),
        "span_f1_75": round(f75, 4),
        "boundary_mae_sec": round(float(np.mean(mae_errors)), 3) if mae_errors else None,
        "clean_videos": clean_total,
        "clean_fp_videos": clean_fp,
        "clean_fp_rate": round(clean_fp / clean_total, 4) if clean_total > 0 else 0.0,
    }
