#!/usr/bin/env bash
# Download COCO 2017 annotations + val2017 images (NOT train2017).
# Usage: bash scripts/download_coco.sh [DEST_DIR]   (default: data/raw/coco)
# Resumable (curl -C -). Never modifies files after extraction.
set -euo pipefail

DEST="${1:-data/raw/coco}"
mkdir -p "$DEST"
cd "$DEST"

BASE="http://images.cocodataset.org"
FILES=(
  "annotations/annotations_trainval2017.zip"
  "zips/val2017.zip"
)

for f in "${FILES[@]}"; do
  name="$(basename "$f")"
  echo ">> $name"
  curl -L --fail --retry 5 -C - -o "$name" "$BASE/$f"
done

# Verify zips are intact before extracting
for z in annotations_trainval2017.zip val2017.zip; do
  unzip -tq "$z" >/dev/null && echo "OK: $z"
done

[ -d annotations ] || unzip -q annotations_trainval2017.zip
[ -d val2017 ] || unzip -q val2017.zip

n=$(find val2017 -name '*.jpg' | wc -l | tr -d ' ')
echo "val2017 images: $n (expected 5000)"

cat > SOURCE.txt <<EOF
Downloaded: $(date -u +"%Y-%m-%dT%H:%M:%SZ")
URLs:
$(for f in "${FILES[@]}"; do echo "  $BASE/$f"; done)
val2017 image count: $n
Licence: annotations CC BY 4.0; images under their individual Flickr licences.
Do not redistribute images; share split ID lists only.
EOF
echo "Wrote $DEST/SOURCE.txt"
