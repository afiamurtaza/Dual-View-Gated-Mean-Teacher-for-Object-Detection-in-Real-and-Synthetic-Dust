#!/usr/bin/env python3
"""Evaluate the 80-class COCO source detector on six-class splits (clean + synthetic dust).

The 80-class checkpoint keeps its 80-class head; predictions are remapped to the six project
classes here (rule 7) using configs/class_map.json (`d2_coco80_index` -> `project_id`).
Other COCO classes are dropped.

Remap + COCO evaluation are Detectron2-free (testable on the Mac); only `run_detector` needs
Detectron2 (Kaggle GPU).

Usage (Kaggle)
  python scripts/eval_source.py \
      --dataset clean=data/processed/coco6/splits/dev.json:/kaggle/input/<coco>/val2017 \
      --dataset mild=data/processed/coco6/synth/dev/mild.json:data/processed/coco6/synth/dev/mild \
      ... --out results/source_dev.json
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

DEFAULT_CONFIG = "COCO-Detection/faster_rcnn_R_50_FPN_1x.yaml"  # Detectron2 model zoo, trained on train2017


def load_remap(class_map_path: Path) -> dict[int, int]:
    """Detectron2 80-class contiguous index -> project category id (1..6)."""
    cm = json.loads(Path(class_map_path).read_text())["classes"]
    return {c["d2_coco80_index"]: c["project_id"] for c in cm}


def remap_detections(image_id: int, boxes_xyxy, scores, classes80, remap: dict[int, int]) -> list[dict]:
    """Detectron2 outputs for one image -> COCO-format detections in project ids."""
    dets = []
    for (x1, y1, x2, y2), s, c in zip(np.asarray(boxes_xyxy), np.asarray(scores), np.asarray(classes80)):
        pid = remap.get(int(c))
        if pid is None:
            continue
        dets.append({"image_id": int(image_id), "category_id": pid,
                     "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(s)})
    return dets


def coco_evaluate(gt_json: Path, dets: list[dict]) -> dict:
    """COCO bbox eval. Returns mAP, mAP50, mAP75, size APs, per-class AP50/AP and GT support.

    A class with zero GT instances gets AP = None (undefined, not zero)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_json))
    cat_ids = sorted(gt.getCatIds())
    names = {c["id"]: c["name"] for c in gt.loadCats(cat_ids)}
    support = {names[c]: len(gt.getAnnIds(catIds=[c], iscrowd=False)) for c in cat_ids}
    n_imgs = len(gt.getImgIds())
    if not dets:
        return {"mAP": 0.0, "mAP50": 0.0, "n_images": n_imgs, "n_dets": 0, "support": support}

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        dt = gt.loadRes(dets)
        E = COCOeval(gt, dt, "bbox")
        E.evaluate(); E.accumulate(); E.summarize()
    st = E.stats
    prec = E.eval["precision"]  # [T, R, K, A, M]; T[0] = IoU .50, A[0] = all, M[-1] = 100 dets

    def ap(k, t=None):
        p = prec[:, :, k, 0, -1] if t is None else prec[t, :, k, 0, -1]
        p = p[p > -1]
        return float(p.mean()) if p.size else None

    per_class = {}
    for k, c in enumerate(E.params.catIds):
        n = names[c]
        per_class[n] = {"AP50": ap(k, 0) if support[n] else None, "AP": ap(k) if support[n] else None,
                        "support": support[n]}
    return {
        "mAP": float(st[0]), "mAP50": float(st[1]), "mAP75": float(st[2]),
        "AP_small": float(st[3]), "AP_medium": float(st[4]), "AP_large": float(st[5]),
        "AR100": float(st[8]),
        "per_class": per_class, "n_images": n_imgs, "n_dets": len(dets),
        "summary_text": buf.getvalue(),
    }


def build_predictor(config_name: str, weights: str | None, score_thresh: float, device: str | None):
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(config_name))
    cfg.MODEL.WEIGHTS = weights or model_zoo.get_checkpoint_url(config_name)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_thresh
    if device:
        cfg.MODEL.DEVICE = device
    assert cfg.INPUT.FORMAT == "BGR"  # we feed cv2.imread output (BGR uint8) directly
    return DefaultPredictor(cfg), cfg


def check_coco80_indices(remap: dict[int, int], class_map_path: Path):
    """Verify class_map d2_coco80_index against Detectron2's own COCO metadata."""
    from detectron2.data.datasets.builtin_meta import COCO_CATEGORIES

    things = [c["name"] for c in COCO_CATEGORIES if c["isthing"]]
    for c in json.loads(Path(class_map_path).read_text())["classes"]:
        got = things[c["d2_coco80_index"]]
        assert got == c["name"], f"class_map mismatch: index {c['d2_coco80_index']} is '{got}', expected '{c['name']}'"


def run_detector(predictor, gt_json: Path, img_root: Path, remap: dict[int, int], limit: int | None = None):
    import cv2
    from tqdm import tqdm

    imgs = json.loads(Path(gt_json).read_text())["images"]
    if limit:
        imgs = imgs[:limit]
    dets = []
    for im in tqdm(imgs, desc=Path(gt_json).stem):
        bgr = cv2.imread(str(Path(img_root) / im["file_name"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(Path(img_root) / im["file_name"])
        inst = predictor(bgr)["instances"].to("cpu")
        dets += remap_detections(im["id"], inst.pred_boxes.tensor.numpy(), inst.scores.numpy(),
                                 inst.pred_classes.numpy(), remap)
    return dets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", required=True, metavar="NAME=GT_JSON:IMG_ROOT")
    ap.add_argument("--class-map", type=Path, default=Path("configs/class_map.json"))
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--weights", default=None, help="default: Detectron2 model zoo checkpoint for --config")
    ap.add_argument("--score-thresh", type=float, default=0.05)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save-dets", action="store_true", help="also save raw detections (for bootstrap later)")
    args = ap.parse_args()

    remap = load_remap(args.class_map)
    check_coco80_indices(remap, args.class_map)
    predictor, cfg = build_predictor(args.config, args.weights, args.score_thresh, args.device)

    results = {"config": args.config, "weights": cfg.MODEL.WEIGHTS, "score_thresh": args.score_thresh,
               "class_map": str(args.class_map), "datasets": {}}
    for spec in args.dataset:
        name, rest = spec.split("=", 1)
        gt_json, img_root = rest.split(":", 1)
        dets = run_detector(predictor, Path(gt_json), Path(img_root), remap, args.limit)
        r = coco_evaluate(Path(gt_json), dets)
        results["datasets"][name] = {k: v for k, v in r.items() if k != "summary_text"}
        print(f"\n== {name}: mAP50={r['mAP50']:.3f}  mAP={r['mAP']:.3f}  ({r['n_images']} imgs)")
        for cname, c in r.get("per_class", {}).items():
            a = "n/a" if c["AP50"] is None else f"{c['AP50']:.3f}"
            print(f"   {cname:<11} AP50={a}  support={c['support']}")
        if args.save_dets:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            (args.out.parent / f"dets_{name}.json").write_text(json.dumps(dets))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))

    names = list(results["datasets"])
    print("\nmAP50 by dataset: " + "  ".join(f"{n}={results['datasets'][n]['mAP50']:.3f}" for n in names))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
