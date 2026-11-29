#!/usr/bin/env python3
"""Build a 6-class Faster R-CNN initialisation from the 80-class Detectron2 COCO checkpoint.

Instead of a random 6-class head, the classifier and box-regression rows of our six classes
(plus background) are copied from the 80-class head, so the 6-class model starts at roughly
the source model's accuracy. Everything else (backbone, FPN, RPN, box head) is copied unchanged.

Detectron2 FastRCNNOutputLayers:
  cls_score.weight  (K+1, D)  rows 0..K-1 = classes (contiguous order), row K = background
  bbox_pred.weight  (4K, D)   class-specific: rows 4c..4c+3 for class c
Output rows follow `model_index` (0..5) in configs/class_map.json, which is the order Detectron2 gives
the project JSON ids 1..6 when the datasets are registered.

Detectron2-free (pickle + numpy).
Usage: python scripts/make_6class_init.py --src model_final_b275ba.pkl --out init_6class.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

CLS_W = "roi_heads.box_predictor.cls_score.weight"
CLS_B = "roi_heads.box_predictor.cls_score.bias"
BOX_W = "roi_heads.box_predictor.bbox_pred.weight"
BOX_B = "roi_heads.box_predictor.bbox_pred.bias"


def slice_head(model: dict, src_indices: list[int]) -> dict:
    k_src = model[CLS_W].shape[0] - 1  # background is the last row
    assert model[BOX_W].shape[0] == 4 * k_src, "expected class-specific box regression"
    cls_rows = list(src_indices) + [k_src]
    box_rows = [4 * c + j for c in src_indices for j in range(4)]
    out = dict(model)
    out[CLS_W] = np.ascontiguousarray(model[CLS_W][cls_rows])
    out[CLS_B] = np.ascontiguousarray(model[CLS_B][cls_rows])
    out[BOX_W] = np.ascontiguousarray(model[BOX_W][box_rows])
    out[BOX_B] = np.ascontiguousarray(model[BOX_B][box_rows])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--class-map", type=Path, default=Path("configs/class_map.json"))
    args = ap.parse_args()

    cm = sorted(json.loads(args.class_map.read_text())["classes"], key=lambda c: c["model_index"])
    src_indices = [c["d2_coco80_index"] for c in cm]
    with args.src.open("rb") as f:
        data = pickle.load(f, encoding="latin1")
    model = data["model"]
    new = slice_head(model, src_indices)
    out = {"model": new, "__author__": f"6-class slice of {args.src.name} (rows {src_indices} + background)"}
    if "matching_heuristics" in data:
        out["matching_heuristics"] = data["matching_heuristics"]
    with args.out.open("wb") as f:
        pickle.dump(out, f)
    print("classes:", [c["name"] for c in cm], "<- 80-class rows", src_indices)
    for k in (CLS_W, CLS_B, BOX_W, BOX_B):
        print(f"  {k}: {model[k].shape} -> {new[k].shape}")
    print("->", args.out)


if __name__ == "__main__":
    main()
