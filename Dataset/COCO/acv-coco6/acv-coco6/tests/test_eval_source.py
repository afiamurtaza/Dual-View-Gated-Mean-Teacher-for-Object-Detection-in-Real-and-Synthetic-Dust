import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_source import coco_evaluate, load_remap, remap_detections  # noqa: E402

CLASS_MAP = ROOT / "configs" / "class_map.json"
DEV = ROOT / "data" / "processed" / "coco6" / "splits" / "dev.json"


def test_remap_table():
    # Detectron2 COCO-80 contiguous: person0 bicycle1 car2 motorcycle3 bus5 truck7
    assert load_remap(CLASS_MAP) == {0: 1, 2: 2, 7: 3, 5: 4, 3: 5, 1: 6}


def test_remap_drops_other_classes_and_converts_boxes():
    r = load_remap(CLASS_MAP)
    d = remap_detections(7, [[10, 20, 50, 80], [0, 0, 5, 5]], [0.9, 0.8], [2, 15], r)  # car, cat
    assert d == [{"image_id": 7, "category_id": 2, "bbox": [10.0, 20.0, 40.0, 60.0], "score": 0.9}]


def test_perfect_detections_give_ap_one():
    gt = json.loads(DEV.read_text())
    dets = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 1.0}
            for a in gt["annotations"] if not a["iscrowd"]]
    r = coco_evaluate(DEV, dets)
    assert r["mAP50"] > 0.99 and r["mAP"] > 0.99
    assert all(c["support"] > 0 for c in r["per_class"].values())


def test_no_detections_is_zero_and_wrong_class_is_low():
    assert coco_evaluate(DEV, [])["mAP50"] == 0.0
    gt = json.loads(DEV.read_text())
    swapped = [{"image_id": a["image_id"], "category_id": a["category_id"] % 6 + 1, "bbox": a["bbox"], "score": 1.0}
               for a in gt["annotations"] if not a["iscrowd"]]
    assert coco_evaluate(DEV, swapped)["mAP50"] < 0.2
