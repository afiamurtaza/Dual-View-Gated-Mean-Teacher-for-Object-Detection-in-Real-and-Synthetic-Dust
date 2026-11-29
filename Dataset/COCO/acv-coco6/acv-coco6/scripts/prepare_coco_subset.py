#!/usr/bin/env python3
"""Filter a COCO 2017 annotation file to the six project classes, remap IDs, clean boxes.

Detectron2-free (stdlib + PIL), so it runs on the Mac and on Kaggle.

Examples
--------
# val2017 on the laptop (with image verification)
python scripts/prepare_coco_subset.py \
    --ann data/raw/coco/annotations/instances_val2017.json \
    --img-root data/raw/coco/val2017 \
    --out data/processed/coco6/val6_all.json --split-name val6_all

# train2017 on the laptop (annotations only, no images -> image check skipped)
python scripts/prepare_coco_subset.py \
    --ann data/raw/coco/annotations/instances_train2017.json \
    --out data/processed/coco6/train6.json --split-name train6

Rules implemented (see Dataset/README.md, COCO step C2)
- keep only the six classes, remapped to project IDs 1-6 (configs/class_map.json)
- clip boxes to the image; drop boxes with either side < MIN_SIDE px (counted)
- keep iscrowd annotations (COCO eval ignores crowd regions)
- drop images with no non-crowd target objects
- optional --require-vehicle: keep only images with >=1 non-crowd vehicle
- if --img-root is given: drop corrupt/missing images, flag non-RGB ones
- dev/eval/probe splits are NOT made here (they come from val2017 via make_splits.py)
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}


def load_class_map(path: Path):
    cm = json.loads(path.read_text())["classes"]
    coco_to_proj = {c["coco_id"]: c["project_id"] for c in cm}
    proj_to_name = {c["project_id"]: c["name"] for c in cm}
    categories = [
        {"id": c["project_id"], "name": c["name"], "supercategory": "traffic"}
        for c in sorted(cm, key=lambda c: c["project_id"])
    ]
    return coco_to_proj, proj_to_name, categories


def clip_box(bbox, w_img, h_img, tol=1e-3):
    """Clip [x,y,w,h] to the image. Returns (box, was_clipped); unclipped boxes are returned unchanged."""
    x, y, w, h = bbox
    if x >= -tol and y >= -tol and x + w <= w_img + tol and y + h <= h_img + tol:
        return list(bbox), False
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(w_img), x + w), min(float(h_img), y + h)
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)], True


def check_image(path: Path):
    """Return (status, mode). status in {'ok', 'missing', 'corrupt'}."""
    from PIL import Image

    if not path.is_file():
        return "missing", None
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:  # verify() invalidates the handle; reopen to decode
            im.load()
            return "ok", im.mode
    except Exception:
        return "corrupt", None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True, type=Path, help="COCO instances_*.json")
    ap.add_argument("--out", required=True, type=Path, help="output six-class JSON")
    ap.add_argument("--split-name", required=True, help="key used in report.json, e.g. val6_all")
    ap.add_argument("--img-root", type=Path, default=None, help="image folder; omit to skip image checks")
    ap.add_argument("--class-map", type=Path, default=Path("configs/class_map.json"))
    ap.add_argument("--report", type=Path, default=None, help="default: <out dir>/report.json")
    ap.add_argument("--min-side", type=float, default=2.0)
    ap.add_argument("--require-vehicle", action="store_true")
    ap.add_argument("--max-images", type=int, default=None, help="optional cap (random, seeded)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-segm", action="store_true", help="keep segmentation polygons (dropped by default)")
    args = ap.parse_args()

    coco_to_proj, proj_to_name, categories = load_class_map(args.class_map)
    src = json.loads(args.ann.read_text())
    images = {im["id"]: im for im in src["images"]}

    drops = Counter()
    anns_by_img = defaultdict(list)
    for a in src["annotations"]:
        if a["category_id"] not in coco_to_proj:
            continue  # other COCO classes become background
        im = images[a["image_id"]]
        bbox, clipped = clip_box(a["bbox"], im["width"], im["height"])
        if clipped:
            drops["boxes_clipped"] += 1
        if bbox[2] < args.min_side or bbox[3] < args.min_side:
            drops["boxes_too_small"] += 1
            continue
        new = {
            "id": a["id"],
            "image_id": a["image_id"],
            "category_id": coco_to_proj[a["category_id"]],
            "bbox": [round(v, 2) for v in bbox],
            "area": min(float(a["area"]), bbox[2] * bbox[3]),
            "iscrowd": int(a.get("iscrowd", 0)),
        }
        if args.keep_segm and "segmentation" in a:
            new["segmentation"] = a["segmentation"]
        anns_by_img[a["image_id"]].append(new)

    def has_target(anns):
        return any(not a["iscrowd"] for a in anns)

    def has_vehicle(anns):
        return any(not a["iscrowd"] and proj_to_name[a["category_id"]] in VEHICLES for a in anns)

    keep_ids = []
    gray_ids = []
    for img_id in sorted(images):
        anns = anns_by_img.get(img_id, [])
        if not has_target(anns):
            drops["images_no_target"] += 1
            continue
        if args.require_vehicle and not has_vehicle(anns):
            drops["images_no_vehicle"] += 1
            continue
        if args.img_root is not None:
            status, mode = check_image(args.img_root / images[img_id]["file_name"])
            if status != "ok":
                drops[f"images_{status}"] += 1
                continue
            if mode != "RGB":
                gray_ids.append(img_id)
                images[img_id]["non_rgb_mode"] = mode
        keep_ids.append(img_id)

    if args.max_images is not None and len(keep_ids) > args.max_images:
        drops["images_capped"] = len(keep_ids) - args.max_images
        rng = random.Random(args.seed)
        keep_ids = sorted(rng.sample(keep_ids, args.max_images))

    out_images = [images[i] for i in keep_ids]
    out_anns = [a for i in keep_ids for a in anns_by_img[i]]

    out = {
        "info": {
            "description": f"COCO 2017 six-class subset ({args.split_name})",
            "source_annotations": str(args.ann),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "require_vehicle": args.require_vehicle,
            "min_side": args.min_side,
            "max_images": args.max_images,
            "seed": args.seed,
        },
        "licenses": src.get("licenses", []),
        "images": out_images,
        "annotations": out_anns,
        "categories": categories,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out))

    # ---- report ----
    per_class = {}
    for pid, name in sorted(proj_to_name.items()):
        inst = [a for a in out_anns if a["category_id"] == pid]
        per_class[name] = {
            "images": len({a["image_id"] for a in inst if not a["iscrowd"]}),
            "instances": sum(1 for a in inst if not a["iscrowd"]),
            "crowd": sum(1 for a in inst if a["iscrowd"]),
        }
    entry = {
        "source": str(args.ann),
        "images_in_source": len(images),
        "images_kept": len(keep_ids),
        "annotations_kept": len(out_anns),
        "non_rgb_images": len(gray_ids),
        "non_rgb_image_ids": gray_ids,
        "image_check": args.img_root is not None,
        "drops": dict(drops),
        "per_class": per_class,
        "options": out["info"],
    }
    report_path = args.report or args.out.parent / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report[args.split_name] = entry
    report_path.write_text(json.dumps(report, indent=2))

    print(f"{args.split_name}: kept {len(keep_ids)}/{len(images)} images, {len(out_anns)} annotations")
    print("drops:", dict(drops))
    for name, c in per_class.items():
        print(f"  {name:<11} images={c['images']:>6} instances={c['instances']:>7} crowd={c['crowd']}")
    if gray_ids:
        print(f"non-RGB images flagged: {len(gray_ids)}")
    print(f"-> {args.out}\n-> {report_path}")


if __name__ == "__main__":
    main()
