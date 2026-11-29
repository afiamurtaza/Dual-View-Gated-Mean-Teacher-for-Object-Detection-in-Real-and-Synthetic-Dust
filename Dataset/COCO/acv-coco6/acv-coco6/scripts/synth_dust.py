#!/usr/bin/env python3
"""Step 7: render synthetic dust for the dev / eval splits (frozen once rendered).

For every image in each split and every severity:
  J (clean, RGB [0,1]) + cached depth d  ->  I = J*t + A*(1-t),  t_c = exp(-beta_c * d)
Boxes are copied unchanged. Per-image parameters are seeded from (seed, split, severity, image_id)
and written to synth_manifest.csv so every result is reproducible.

Also writes COCO JSONs for Detectron2 registration:
  splits/{dev,eval,probe}.json                -> clean images, image root = raw val2017
  synth/<split>/<severity>.json               -> image root = synth/<split>/<severity>/

Usage
  python scripts/synth_dust.py                             # render dev + eval at all severities
  python scripts/synth_dust.py --splits dev                # dev only (for tuning)
  python scripts/synth_dust.py --splits dev --limit 8 --out-root /tmp/s   # quick look
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zlib
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dust import bgr_uint8_to_rgb_float, rgb_float_to_bgr_uint8, synthesize  # noqa: E402

MANIFEST_FIELDS = ["image_id", "split", "severity", "beta_r", "beta_g", "beta_b",
                   "A_r", "A_g", "A_b", "near_offset", "seed", "depth_model", "gen_version", "file", "sha1"]


def image_params(cfg, split, severity, image_id):
    """Deterministic per-image parameters (independent of processing order)."""
    key = f"{cfg['seed']}|{split}|{severity}|{image_id}".encode()
    seed = zlib.crc32(key)
    rng = np.random.default_rng(seed)
    pal = np.asarray(cfg["airlight_palette"], np.float32)
    A = pal[rng.integers(len(pal))] + rng.uniform(-1, 1, 3) * cfg["jitter"]["airlight_abs"]
    beta = cfg["severities"][severity] * rng.uniform(1 - cfg["jitter"]["beta_rel"], 1 + cfg["jitter"]["beta_rel"])
    beta_rgb = beta * np.asarray(cfg["channel_ratio"], np.float32)
    return np.clip(A, 0, 1), beta_rgb, seed


def subset_json(src, ids):
    ids = set(ids)
    return {**{k: v for k, v in src.items() if k not in ("images", "annotations")},
            "images": [im for im in src["images"] if im["id"] in ids],
            "annotations": [a for a in src["annotations"] if a["image_id"] in ids]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/dust_levels.yaml"))
    ap.add_argument("--ann", type=Path, default=Path("data/processed/coco6/val6_all.json"))
    ap.add_argument("--img-root", type=Path, default=Path("data/raw/coco/val2017"))
    ap.add_argument("--depth-dir", type=Path, default=Path("data/processed/coco6/depth"))
    ap.add_argument("--split-dir", type=Path, default=Path("data/processed/coco6/splits"))
    ap.add_argument("--out-root", type=Path, default=Path("data/processed/coco6"))
    ap.add_argument("--splits", nargs="+", default=["dev", "eval"])
    ap.add_argument("--severities", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N images per split (for quick looks)")
    ap.add_argument("--force", action="store_true", help="re-render an already rendered eval split")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    sevs = args.severities or list(cfg["severities"])
    src = json.loads(args.ann.read_text())
    files = {im["id"]: im["file_name"] for im in src["images"]}
    depth_meta = json.loads((args.depth_dir / "meta.json").read_text())
    depth_model = f"{depth_meta['model']}@{(depth_meta.get('model_revision') or '')[:8]}"

    # clean split JSONs (all three splits)
    for s in ("dev", "eval", "probe"):
        p = args.split_dir / f"{s}_ids.txt"
        if p.exists():
            ids = [int(x) for x in p.read_text().split()]
            (args.split_dir / f"{s}.json").write_text(json.dumps(subset_json(src, ids)))

    manifest_path = args.out_root / "synth_manifest.csv"
    rows = {}
    if manifest_path.exists():
        with manifest_path.open() as f:
            rows = {(r["split"], r["severity"], r["image_id"]): r for r in csv.DictReader(f)}

    for split in args.splits:
        ids = [int(x) for x in (args.split_dir / f"{split}_ids.txt").read_text().split()]
        if args.limit:
            ids = ids[: args.limit]
        if split == "eval" and not args.force and (args.out_root / "synth" / "eval").exists():
            raise SystemExit("synth/eval already rendered (frozen). Use --force only if you mean it.")
        missing = [i for i in ids if not (args.depth_dir / f"{i}.npy").exists()]
        if missing:
            raise SystemExit(f"{len(missing)} {split} images have no cached depth, e.g. {missing[:5]}. Run compute_depth.py.")
        for sev in sevs:
            out_dir = args.out_root / "synth" / split / sev
            out_dir.mkdir(parents=True, exist_ok=True)
            for i in tqdm(ids, desc=f"{split}/{sev}"):
                J = bgr_uint8_to_rgb_float(cv2.imread(str(args.img_root / files[i]), cv2.IMREAD_COLOR))
                d = np.load(args.depth_dir / f"{i}.npy").astype(np.float32)
                if d.shape != J.shape[:2]:
                    raise SystemExit(f"depth/image size mismatch for {i}: {d.shape} vs {J.shape[:2]}")
                off = float(cfg.get("near_offset", 0.0))
                d = off + (1.0 - off) * d
                A, beta_rgb, seed = image_params(cfg, split, sev, i)
                I, _ = synthesize(J, d, beta_rgb, A)
                out_bgr = rgb_float_to_bgr_uint8(I)
                ok, buf = cv2.imencode(".jpg", out_bgr, [cv2.IMWRITE_JPEG_QUALITY, cfg["jpeg_quality"]])
                assert ok
                (out_dir / files[i]).write_bytes(buf.tobytes())
                rows[(split, sev, str(i))] = {
                    "image_id": i, "split": split, "severity": sev,
                    "beta_r": f"{beta_rgb[0]:.5f}", "beta_g": f"{beta_rgb[1]:.5f}", "beta_b": f"{beta_rgb[2]:.5f}",
                    "A_r": f"{A[0]:.5f}", "A_g": f"{A[1]:.5f}", "A_b": f"{A[2]:.5f}",
                    "near_offset": cfg.get("near_offset", 0.0), "seed": seed, "depth_model": depth_model, "gen_version": cfg["gen_version"],
                    "file": str(Path("synth") / split / sev / files[i]),
                    "sha1": hashlib.sha1(buf.tobytes()).hexdigest(),
                }
            (args.out_root / "synth" / split / f"{sev}.json").write_text(json.dumps(subset_json(src, ids)))

    with manifest_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for k in sorted(rows, key=lambda k: (k[0], k[1], int(k[2]))):
            w.writerow(rows[k])
    print(f"manifest: {len(rows)} rows -> {manifest_path}")


if __name__ == "__main__":
    main()
