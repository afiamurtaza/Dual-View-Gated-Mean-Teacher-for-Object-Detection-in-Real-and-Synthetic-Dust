#!/usr/bin/env python3
"""Step 5: scene-level dev / eval / probe splits of the screened val2017 pool.

- Pool = images marked keep=y in screening.csv.
- Split by scene (image) BEFORE any dust is generated; every dusty variant inherits its scene's split.
- Multi-label greedy stratification (seeded) so rare classes (bus, motorcycle, bicycle) get
  support in every split in roughly the target ratios.
- Refuses to overwrite existing split files unless --force (splits are frozen once made).

Usage
  python scripts/make_splits.py                    # defaults: 0.4/0.4/0.2, seed 0
  python scripts/make_splits.py --out-dir /tmp/x   # dry run elsewhere
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("dev", "eval", "probe")


def stratified_split(labels: dict[int, Counter], ratios: dict[str, float], seed: int) -> dict[str, list[int]]:
    """labels: image_id -> Counter(class -> non-crowd instance count).

    Greedy iterative stratification (Sechidis et al. 2011, simplified): images are assigned
    rarest-class first, each to the split with the largest remaining demand for that class.
    """
    rng = random.Random(seed)
    ids = sorted(labels)
    rng.shuffle(ids)  # seeded tie-breaking

    n = len(ids)
    class_imgs = Counter(c for i in ids for c in labels[i])
    # remaining demand: images per split, and images-containing-class per split
    need_total = {s: ratios[s] * n for s in SPLITS}
    need_cls = {s: {c: ratios[s] * k for c, k in class_imgs.items()} for s in SPLITS}

    def rarest(i):
        cs = labels[i]
        return min(class_imgs[c] for c in cs) if cs else float("inf")

    order = sorted(ids, key=rarest)  # stable: keeps shuffled order among ties
    out = {s: [] for s in SPLITS}
    for i in order:
        cs = list(labels[i])
        key_cls = min(cs, key=lambda c: class_imgs[c]) if cs else None

        def score(s):
            cls_need = need_cls[s][key_cls] if key_cls is not None else 0.0
            return (cls_need, need_total[s])

        best = max(SPLITS, key=score)
        out[best].append(i)
        need_total[best] -= 1
        for c in cs:
            need_cls[best][c] -= 1
    return {s: sorted(v) for s, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", type=Path, default=Path("data/processed/coco6/val6_all.json"))
    ap.add_argument("--screening", type=Path, default=Path("data/processed/coco6/screening.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/coco6/splits"))
    ap.add_argument("--report", type=Path, default=None, help="default: <out-dir>/../report.json")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.4, 0.4, 0.2], metavar=("DEV", "EVAL", "PROBE"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="overwrite existing (frozen) split files")
    args = ap.parse_args()

    if abs(sum(args.ratios) - 1) > 1e-6:
        ap.error("ratios must sum to 1")
    ratios = dict(zip(SPLITS, args.ratios))

    out_files = {s: args.out_dir / f"{s}_ids.txt" for s in SPLITS}
    if not args.force and any(p.exists() for p in out_files.values()):
        raise SystemExit(f"Split files already exist in {args.out_dir} (frozen). Use --force only if you mean it.")

    with args.screening.open() as f:
        rows = list(csv.DictReader(f))
    keep = {int(r["image_id"]) for r in rows if r["keep"] == "y"}
    if not keep:
        raise SystemExit("No kept images in screening.csv")

    d = json.loads(args.ann.read_text())
    names = {c["id"]: c["name"] for c in d["categories"]}
    labels = {i: Counter() for i in keep}
    inst = {i: Counter() for i in keep}
    for a in d["annotations"]:
        if a["image_id"] in keep and not a["iscrowd"]:
            labels[a["image_id"]][a["category_id"]] = 1
            inst[a["image_id"]][a["category_id"]] += 1
    missing = keep - {im["id"] for im in d["images"]}
    if missing:
        raise SystemExit(f"{len(missing)} kept ids not in {args.ann}: {sorted(missing)[:5]}...")

    splits = stratified_split(labels, ratios, args.seed)

    # sanity: disjoint and complete
    all_ids = [i for s in SPLITS for i in splits[s]]
    assert len(all_ids) == len(set(all_ids)) == len(keep)

    summary = {
        "seed": args.seed,
        "ratios": ratios,
        "pool_size": len(keep),
        "screening_sha256": hashlib.sha256(args.screening.read_bytes()).hexdigest(),
        "splits": {},
    }
    print(f"pool: {len(keep)} kept scenes, seed={args.seed}")
    print(f"{'split':<6} {'imgs':>5}  " + "  ".join(f"{names[c]:>10}" for c in sorted(names)) + "   (images / instances)")
    for s in SPLITS:
        ids = splits[s]
        per_cls = {}
        for c in sorted(names):
            per_cls[names[c]] = {
                "images": sum(1 for i in ids if labels[i][c]),
                "instances": sum(inst[i][c] for i in ids),
            }
        summary["splits"][s] = {"images": len(ids), "per_class": per_cls}
        print(f"{s:<6} {len(ids):>5}  " + "  ".join(f"{v['images']:>4}/{v['instances']:<5}" for v in per_cls.values()))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        out_files[s].write_text("".join(f"{i}\n" for i in splits[s]))
    (args.out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2))

    report_path = args.report or args.out_dir.parent / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report["splits"] = summary
    report_path.write_text(json.dumps(report, indent=2))

    thin = [(s, n) for s in SPLITS for n, v in summary["splits"][s]["per_class"].items() if v["instances"] < 10]
    if thin:
        print("WARNING: classes with <10 instances:", thin)
    print(f"-> {args.out_dir}/{{dev,eval,probe}}_ids.txt, split_summary.json")


if __name__ == "__main__":
    main()
