"""Pack raw cues.jsonl + splits.json into fixed 1024-token windows for mmBERT-small."""
import argparse
import bisect
import json
import pickle
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = "jhu-clsp/mmBERT-small"
SEQ_LEN = 1024
OVERLAP = 128
STRIDE = SEQ_LEN - OVERLAP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--raw", default=str(REPO_ROOT / "data/raw/cues.jsonl"))
    ap.add_argument("--splits", default=str(REPO_ROOT / "data/splits.json"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "data/packed"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model_id)
    pad_id = tok.pad_token_id
    assert pad_id is not None

    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    split_map = {vid: sp for sp in ("train", "val", "test") for vid in splits[sp]}

    by_split_vids = {"train": [], "val": [], "test": []}
    seen = set()
    with Path(args.raw).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            vid = r["videoID"]
            if vid in seen or vid not in split_map:
                continue
            seen.add(vid)
            by_split_vids[split_map[vid]].append(r)

    for sp in ("train", "val", "test"):
        vids = by_split_vids[sp]
        win_ids, win_masks, win_labels = [], [], []
        win_vid_idx, win_starts, win_vlens = [], [], []
        eval_meta = []

        for r in vids:
            cues = r["cues"]
            positives = r["positives"]

            parts, cue_char_starts, cue_char_ends, cue_y = [], [], [], []
            cur = 0
            for idx, c in enumerate(cues):
                t = c["text"]
                if idx > 0:
                    parts.append("\n")
                    cur += 1
                cue_char_starts.append(cur)
                parts.append(t)
                cur += len(t)
                cue_char_ends.append(cur)
                mid = 0.5 * (float(c["from"]) + float(c["to"]))
                cue_y.append(1 if any(s <= mid <= e for s, e, _ in positives) else 0)

            full_text = "".join(parts)
            enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
            seq_ids = enc["input_ids"]
            offsets = enc["offset_mapping"]
            T = len(seq_ids)
            if T == 0:
                continue

            seq_labels = [-100] * T
            cue_tok_lists = [[] for _ in range(len(cues))]
            for t_idx, (cs, ce) in enumerate(offsets):
                if ce <= cs or full_text[cs:ce] == "\n":
                    continue
                c_mid = 0.5 * (cs + ce)
                ci = bisect.bisect_right(cue_char_starts, c_mid) - 1
                if 0 <= ci < len(cues) and cue_char_starts[ci] <= c_mid <= cue_char_ends[ci]:
                    seq_labels[t_idx] = cue_y[ci]
                    cue_tok_lists[ci].append(t_idx)

            cue_spans = [(lst[0], lst[-1] + 1) if lst else (0, 0) for lst in cue_tok_lists]
            starts = [0] if T <= SEQ_LEN else list(range(0, T, STRIDE))
            if len(starts) > 1 and starts[-1] + SEQ_LEN > T and (starts[-2] + SEQ_LEN) >= T:
                starts.pop()

            v_idx = len(eval_meta) if sp in ("val", "test") else 0
            for st in starts:
                chunk_ids = seq_ids[st : st + SEQ_LEN]
                chunk_lbls = seq_labels[st : st + SEQ_LEN]
                vlen = len(chunk_ids)
                pad_n = SEQ_LEN - vlen
                if pad_n > 0:
                    chunk_ids = chunk_ids + [pad_id] * pad_n
                    chunk_lbls = chunk_lbls + [-100] * pad_n
                    mask = [1] * vlen + [0] * pad_n
                else:
                    mask = [1] * SEQ_LEN

                win_ids.append(chunk_ids)
                win_masks.append(mask)
                win_labels.append(chunk_lbls)
                win_vid_idx.append(v_idx)
                win_starts.append(st)
                win_vlens.append(vlen)

            if sp in ("val", "test"):
                eval_meta.append({
                    "videoID": r["videoID"],
                    "source": r["source"],
                    "label_tier": r.get("label_tier", "unknown"),
                    "cues": cues,
                    "positives": positives,
                    "total_tokens": T,
                    "cue_spans": cue_spans,
                })

        arr_ids = np.asarray(win_ids, dtype=np.int32)
        arr_labels = np.asarray(win_labels, dtype=np.int16)
        np.savez(
            out_dir / f"{sp}_windows.npz",
            input_ids=arr_ids,
            attention_mask=np.asarray(win_masks, dtype=np.uint8),
            labels=arr_labels,
            vid_idx=np.asarray(win_vid_idx, dtype=np.int32),
            starts=np.asarray(win_starts, dtype=np.int32),
            vlens=np.asarray(win_vlens, dtype=np.int32),
        )
        if eval_meta:
            with (out_dir / f"{sp}_meta.pkl").open("wb") as pf:
                pickle.dump(eval_meta, pf, protocol=pickle.HIGHEST_PROTOCOL)

        pos_cnt = int((arr_labels == 1).sum())
        neg_cnt = int((arr_labels == 0).sum())
        print(f"[{sp}] videos={len(vids)} windows={len(arr_ids)} pos={pos_cnt:,} ({100*pos_cnt/max(1,pos_cnt+neg_cnt):.2f}%) neg={neg_cnt:,}")


if __name__ == "__main__":
    main()
