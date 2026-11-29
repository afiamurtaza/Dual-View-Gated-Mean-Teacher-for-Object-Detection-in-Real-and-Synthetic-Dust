#!/usr/bin/env python3
"""Step 9: ground-truth overlay grids per split and condition (sanity check + report figures).

Writes results/figures/gt_<split>_<condition>.jpg: a grid of N images (same scenes across conditions)
with GT boxes drawn. Also writes results/figures/severity_strip_<split>.jpg: a few scenes x all conditions.

Usage
  python scripts/viz_gt.py                 # dev, eval, probe; 20 images each
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import yaml

COLOURS = {1: (60, 180, 75), 2: (230, 50, 50), 3: (0, 140, 255), 4: (200, 0, 200), 5: (255, 200, 0), 6: (0, 220, 220)}


def draw(img_path, anns, names, w=320, h=220, title=None):
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    sx, sy = w / img.shape[1], h / img.shape[0]
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    for a in anns:
        x, y, bw, bh = a["bbox"]
        c = COLOURS[a["category_id"]]
        p1, p2 = (int(x * sx), int(y * sy)), (int((x + bw) * sx), int((y + bh) * sy))
        cv2.rectangle(img, p1, p2, c, 1 if a["iscrowd"] else 2)
        cv2.putText(img, names[a["category_id"]][:4], (p1[0] + 2, max(p1[1] - 3, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1, cv2.LINE_AA)
    if title:
        cv2.rectangle(img, (0, 0), (w, 16), (0, 0, 0), -1)
        cv2.putText(img, title, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def grid(tiles, cols):
    blank = np.zeros_like(tiles[0])
    tiles = tiles + [blank] * (-len(tiles) % cols)
    return np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco6", type=Path, default=Path("data/processed/coco6"))
    ap.add_argument("--img-root", type=Path, default=Path("data/raw/coco/val2017"))
    ap.add_argument("--config", type=Path, default=Path("configs/dust_levels.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sevs = list(yaml.safe_load(args.config.read_text())["severities"])
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "eval", "probe"):
        d = json.loads((args.coco6 / "splits" / f"{split}.json").read_text())
        names = {c["id"]: c["name"] for c in d["categories"]}
        anns = {}
        for a in d["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)
        ims = random.Random(f"{args.seed}|{split}").sample(d["images"], min(args.n, len(d["images"])))
        conds = ["clean"] + ([] if split == "probe" else sevs)
        for cond in conds:
            root = args.img_root if cond == "clean" else args.coco6 / "synth" / split / cond
            tiles = [draw(root / im["file_name"], anns.get(im["id"], []), names, title=f"{im['id']} {cond}") for im in ims]
            p = args.out / f"gt_{split}_{cond}.jpg"
            cv2.imwrite(str(p), grid(tiles, 5), [cv2.IMWRITE_JPEG_QUALITY, 85])
            print("->", p)
        if split != "probe":
            rows = []
            for im in ims[:4]:
                rows.append(np.hstack([draw((args.img_root if c == "clean" else args.coco6 / "synth" / split / c) / im["file_name"],
                                            anns.get(im["id"], []), names, title=c) for c in conds]))
            p = args.out / f"severity_strip_{split}.jpg"
            cv2.imwrite(str(p), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
            print("->", p)


if __name__ == "__main__":
    main()
