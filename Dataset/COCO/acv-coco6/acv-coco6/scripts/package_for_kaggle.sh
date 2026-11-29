#!/usr/bin/env bash
# Bundle code + processed COCO6 data (no raw images, no depth) into a zip for a private Kaggle dataset.
# Usage: bash scripts/package_for_kaggle.sh   -> dist/acv-coco6.zip
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=dist/acv-coco6
rm -rf "$OUT" "$OUT.zip"
mkdir -p "$OUT/data/processed/coco6"
cp -R configs dust scripts tests "$OUT/"
find "$OUT" -name '__pycache__' -prune -exec rm -rf {} +
P=data/processed/coco6
cp "$P/train6.json" "$P/val6_all.json" "$P/report.json" "$P/synth_manifest.csv" "$OUT/$P/"
cp COCO_DATA_PREP.md HANDOFF.md "$OUT/"
[ -d "$P/streams" ] && cp -R "$P/streams" "$OUT/$P/"
mkdir -p "$OUT/results" && cp -R results/figures "$OUT/results/" 2>/dev/null || true
mkdir -p "$OUT/results/kaggle/01_source_eval" && cp results/kaggle/01_source_eval/*.json results/kaggle/01_source_eval/*.png "$OUT/results/kaggle/01_source_eval/" 2>/dev/null || true
mkdir -p "$OUT/$P/splits" && cp "$P"/splits/*.json "$P"/splits/*_ids.txt "$OUT/$P/splits/"
[ -d "$P/synth" ] && cp -R "$P/synth" "$OUT/$P/"
# clean val2017 images for the screened splits only (dev/eval/probe), so Kaggle needs no COCO dataset for eval.
# Keep the Kaggle dataset PRIVATE: COCO images keep their Flickr licences (share ID lists, not images, publicly).
mkdir -p "$OUT/data/raw/coco/val2017"
cat "$P"/splits/{dev,eval,probe}_ids.txt | while read -r i; do
  cp "data/raw/coco/val2017/$(printf '%012d' "$i").jpg" "$OUT/data/raw/coco/val2017/"
done
echo "bundled $(ls "$OUT/data/raw/coco/val2017" | wc -l | tr -d ' ') clean val2017 images"
(cd dist && zip -qr acv-coco6.zip acv-coco6)
echo "-> dist/acv-coco6.zip ($(du -h dist/acv-coco6.zip | cut -f1))"
