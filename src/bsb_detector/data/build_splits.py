"""Build stratified 8:1:1 train/val/test splits by videoID from data/raw/cues.jsonl."""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(REPO_ROOT / "data/raw/cues.jsonl"))
    ap.add_argument("--out", default=str(REPO_ROOT / "data/splits.json"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows, seen = [], set()
    with Path(args.raw).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r["videoID"] in seen:
                continue
            seen.add(r["videoID"])
            rows.append(r)

    strata = defaultdict(list)
    for r in rows:
        strata[(1 if r["positives"] else 0, r["source"])].append(r)

    rng = random.Random(args.seed)
    train_ids, val_ids, test_ids = [], [], []
    for _, grp in sorted(strata.items()):
        v1_grp = [r["videoID"] for r in grp if r.get("label_tier") in ("v1", "clean_v1", "clean_v0_hv")]
        other_grp = [r["videoID"] for r in grp if r.get("label_tier") not in ("v1", "clean_v1", "clean_v0_hv")]
        rng.shuffle(v1_grp)
        rng.shuffle(other_grp)
        n_total = len(grp)
        n_val = max(1, round(n_total * 0.1)) if n_total >= 10 else 0
        n_test = max(1, round(n_total * 0.1)) if n_total >= 10 else 0

        val_take = v1_grp[:n_val]
        rem_v1 = v1_grp[n_val:]
        test_take = rem_v1[:n_test]
        rem_v1 = rem_v1[n_test:]

        if len(val_take) < n_val:
            need = n_val - len(val_take)
            val_take += other_grp[:need]
            other_grp = other_grp[need:]
        if len(test_take) < n_test:
            need = n_test - len(test_take)
            test_take += other_grp[:need]
            other_grp = other_grp[need:]

        val_ids.extend(val_take)
        test_ids.extend(test_take)
        train_ids.extend(rem_v1 + other_grp)

    rng.shuffle(train_ids)
    rng.shuffle(val_ids)
    rng.shuffle(test_ids)

    splits = {
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
        "meta": {
            "total": len(rows),
            "counts": {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
            "sources": dict(Counter(r["source"] for r in rows)),
            "label_tiers": dict(Counter(r.get("label_tier", "unknown") for r in rows)),
            "clean_videos": sum(1 for r in rows if not r["positives"]),
            "pos_videos": sum(1 for r in rows if r["positives"]),
        },
    }
    Path(args.out).write_text(json.dumps(splits, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SPLITS SUMMARY:", json.dumps(splits["meta"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
