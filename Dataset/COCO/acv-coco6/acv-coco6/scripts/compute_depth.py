#!/usr/bin/env python3
"""Step 6: cache monocular depth for the screening candidates (or given ID lists).

Model: Depth Anything V2 Small (HF transformers). Its raw output is RELATIVE INVERSE depth
(affine-invariant disparity: larger = nearer). We convert per image to a normalised depth
d in [0, 1] with near = 0 and far = 1:

    lo, hi = percentile(disp, 1), percentile(disp, 99)
    d = 1 - clip((disp - lo) / (hi - lo), 0, 1)

This is a relative, per-image depth proxy (no metric scale), so `beta` in t = exp(-beta * d)
is in "per scene depth range" units. Saved as float16 .npy at the original image resolution.

Usage
  python scripts/compute_depth.py                                  # all vehicle candidates in val6_all
  python scripts/compute_depth.py --ids data/processed/coco6/splits/dev_ids.txt ...
  python scripts/compute_depth.py --limit 5 --preview-dir /tmp/dp  # quick check
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
VEHICLE_IDS = {2, 3, 4, 5, 6}


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def normalise(disp: np.ndarray, lo_p=1.0, hi_p=99.0) -> np.ndarray:
    lo, hi = np.percentile(disp, [lo_p, hi_p])
    if hi - lo < 1e-6:
        return np.zeros_like(disp, dtype=np.float32)
    return 1.0 - np.clip((disp - lo) / (hi - lo), 0.0, 1.0)


def default_ids(ann: Path, report: Path):
    d = json.loads(ann.read_text())
    non_rgb = set()
    if report.exists():
        non_rgb = set(json.loads(report.read_text()).get("val6_all", {}).get("non_rgb_image_ids", []))
    veh = {a["image_id"] for a in d["annotations"] if not a["iscrowd"] and a["category_id"] in VEHICLE_IDS}
    return sorted(veh - non_rgb)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", type=Path, default=Path("data/processed/coco6/val6_all.json"))
    ap.add_argument("--report", type=Path, default=Path("data/processed/coco6/report.json"))
    ap.add_argument("--img-root", type=Path, default=Path("data/raw/coco/val2017"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/coco6/depth"))
    ap.add_argument("--ids", type=Path, nargs="*", help="ID list files; default = all vehicle candidates")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--preview-dir", type=Path, default=None, help="also save depth PNGs here")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    if args.ids:
        ids = sorted({int(x) for p in args.ids for x in p.read_text().split()})
    else:
        ids = default_ids(args.ann, args.report)
    if args.limit:
        ids = ids[: args.limit]
    files = {im["id"]: im["file_name"] for im in json.loads(args.ann.read_text())["images"]}

    device = pick_device()
    proc = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForDepthEstimation.from_pretrained(args.model).to(device).eval()
    revision = getattr(model.config, "_commit_hash", None)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    todo = [i for i in ids if args.overwrite or not (args.out_dir / f"{i}.npy").exists()]
    print(f"{len(ids)} images, {len(ids) - len(todo)} cached, {len(todo)} to compute on {device}")
    t0 = time.time()
    for i in tqdm(todo):
        img = Image.open(args.img_root / files[i]).convert("RGB")
        inputs = proc(images=img, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs)
        disp = proc.post_process_depth_estimation(out, target_sizes=[(img.height, img.width)])[0]["predicted_depth"]
        d = normalise(disp.float().cpu().numpy())
        np.save(args.out_dir / f"{i}.npy", d.astype(np.float16))
        if args.preview_dir:
            Image.fromarray((d * 255).astype(np.uint8)).save(args.preview_dir / f"{i}_depth.png")
            img.save(args.preview_dir / f"{i}_rgb.jpg")

    meta_path = args.out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({
        "model": args.model,
        "model_revision": revision,
        "raw_output": "relative inverse depth (disparity-like, larger = nearer)",
        "normalisation": "d = 1 - clip((disp - p1) / (p99 - p1), 0, 1); near=0, far=1; per image",
        "dtype": "float16",
        "resolution": "original image size (post_process_depth_estimation)",
        "torch": torch.__version__,
        "device_last_run": device,
        "n_cached": len(list(args.out_dir.glob("*.npy"))),
    })
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {args.out_dir} (meta.json updated)")


if __name__ == "__main__":
    main()
