"""Build deterministic positive & clean candidate pools from a bsbsb snapshot."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
POS_CATS = {"sponsor", "selfpromo"}
MIN_DUR = 30.0
MAX_DUR = 2400.0


def merge_intervals(intervals: list[tuple[float, float, str]]) -> list[list]:
    if not intervals:
        return []
    sorted_iv = sorted(intervals, key=lambda x: (x[0], x[1]))
    merged: list[list] = []
    for s, e, cat in sorted_iv:
        if not merged or s > merged[-1][1]:
            merged.append([round(s, 3), round(e, 3), cat])
        else:
            merged[-1][1] = round(max(merged[-1][1], e), 3)
            if merged[-1][2] != cat and "sponsor" in (merged[-1][2], cat):
                merged[-1][2] = "sponsor"
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap-dir", default=str(REPO_ROOT / "data/snapshot/extracted"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "data/candidates"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    snap_dir = Path(args.snap_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    catvote_pos_uuids = set()
    cv_path = snap_dir / "categoryVotes.csv"
    if cv_path.exists():
        with cv_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["category"] in POS_CATS and int(float(row["votes"])) >= 1:
                    catvote_pos_uuids.add(row["UUID"].strip())

    by_vc: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with (snap_dir / "sponsorTimes.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vid = row["videoID"].strip()
            cid = row["cid"].strip()
            if not vid.startswith("BV") or not cid:
                continue
            by_vc[(vid, cid)].append(row)

    by_vid: dict[str, list[tuple[str, list[dict]]]] = defaultdict(list)
    for (vid, cid), rows in by_vc.items():
        by_vid[vid].append((cid, rows))

    pos_v1, pos_v0_hv, clean_v1, clean_v0_hv = [], [], [], []
    for vid, cid_groups in by_vid.items():
        cid_groups.sort(
            key=lambda g: (
                sum(max(0, int(float(r["votes"]))) for r in g[1]),
                sum(int(float(r["views"])) for r in g[1]),
                len(g[1]),
            ),
            reverse=True,
        )
        cid, rows = cid_groups[0]
        dur = float(rows[0]["videoDuration"] or 0)
        if dur < MIN_DUR or dur > MAX_DUR:
            continue

        v1_pos = [
            r for r in rows
            if int(float(r["votes"])) >= 1 and r["shadowHidden"] == "0" and r["hidden"] == "0"
            and r["category"] in POS_CATS and r["actionType"] == "skip"
            and float(r["endTime"]) > float(r["startTime"])
        ]
        v0_pos = [
            r for r in rows
            if int(float(r["votes"])) == 0 and r["shadowHidden"] == "0" and r["hidden"] == "0"
            and r["category"] in POS_CATS and r["actionType"] == "skip"
            and float(r["endTime"]) > float(r["startTime"])
        ]

        if v1_pos:
            has_disjoint_v0 = any(
                not any(min(float(r0["endTime"]), float(r1["endTime"])) - max(float(r0["startTime"]), float(r1["startTime"])) > -5.0 for r1 in v1_pos)
                for r0 in v0_pos
            )
            if not has_disjoint_v0:
                ivs = [(max(0.0, float(r["startTime"])), min(dur, float(r["endTime"])), r["category"]) for r in v1_pos]
                ivs = [x for x in ivs if x[1] > x[0]]
                if ivs:
                    pos_v1.append({"videoID": vid, "cid": cid, "duration": dur, "label_tier": "v1", "positives": merge_intervals(ivs)})
            continue

        has_any_pos = any((r["category"] in POS_CATS or r["UUID"].strip() in catvote_pos_uuids) and r["shadowHidden"] == "0" for r in rows)
        if not has_any_pos:
            valid_neg_v1 = [
                r for r in rows if int(float(r["votes"])) >= 1 and r["shadowHidden"] == "0" and r["hidden"] == "0"
                and r["actionType"] == "skip" and r["category"] not in POS_CATS
            ]
            valid_neg_v0 = [
                r for r in rows if int(float(r["votes"])) >= 0 and int(float(r["views"])) >= 5
                and r["shadowHidden"] == "0" and r["hidden"] == "0"
                and r["actionType"] == "skip" and r["category"] not in POS_CATS
            ]
            if valid_neg_v1:
                clean_v1.append({"videoID": vid, "cid": cid, "duration": dur, "label_tier": "clean_v1", "positives": []})
            elif valid_neg_v0:
                clean_v0_hv.append({"videoID": vid, "cid": cid, "duration": dur, "label_tier": "clean_v0_hv", "positives": []})
        else:
            has_down = any(r["category"] in POS_CATS and int(float(r["votes"])) < 0 for r in rows)
            has_full = any(r["category"] in POS_CATS and r["actionType"] == "full" for r in rows)
            hv_pos = [
                r for r in rows
                if int(float(r["votes"])) >= 0 and int(float(r["views"])) >= 10
                and r["shadowHidden"] == "0" and r["hidden"] == "0"
                and r["category"] in POS_CATS and r["actionType"] == "skip"
                and float(r["endTime"]) > float(r["startTime"])
            ]
            low_pos = [
                r for r in rows
                if int(float(r["votes"])) == 0 and int(float(r["views"])) < 10
                and r["shadowHidden"] == "0" and r["hidden"] == "0"
                and r["category"] in POS_CATS and r["actionType"] == "skip"
            ]
            if hv_pos and not has_down and not has_full:
                has_disjoint_low = any(
                    not any(min(float(rl["endTime"]), float(rh["endTime"])) - max(float(rl["startTime"]), float(rh["startTime"])) > -5.0 for rh in hv_pos)
                    for rl in low_pos
                )
                if not has_disjoint_low:
                    ivs = [(max(0.0, float(r["startTime"])), min(dur, float(r["endTime"])), r["category"]) for r in hv_pos]
                    ivs = [x for x in ivs if x[1] > x[0]]
                    if ivs:
                        pos_v0_hv.append({"videoID": vid, "cid": cid, "duration": dur, "label_tier": "v0_hv", "positives": merge_intervals(ivs)})

    rng = random.Random(args.seed)
    for lst in (pos_v1, pos_v0_hv, clean_v1, clean_v0_hv):
        rng.shuffle(lst)

    for name, data in [
        ("pos_v1.jsonl", pos_v1), ("pos_v0_hv.jsonl", pos_v0_hv),
        ("clean_v1.jsonl", clean_v1), ("clean_v0_hv.jsonl", clean_v0_hv),
    ]:
        with (out_dir / name).open("w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {"pos_v1": len(pos_v1), "pos_v0_hv": len(pos_v0_hv), "clean_v1": len(clean_v1), "clean_v0_hv": len(clean_v0_hv)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("CANDIDATE SUMMARY:", summary)


if __name__ == "__main__":
    main()
