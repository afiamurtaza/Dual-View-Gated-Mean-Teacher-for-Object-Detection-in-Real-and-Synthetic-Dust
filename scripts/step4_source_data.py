"""Offline, labelled SOURCE preparation. Never called by target adaptation.

Download a fixed subset of the supplied COCO train6 image inventory from
COCO's public S3 bucket using verified HTTPS. Frozen handoff files stay read-only.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import random
import time
import urllib.request
from PIL import Image

NATIVE_BY_NAME = dict(person=0, car=2, truck=7, bus=5, motorcycle=3, bicycle=1)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare_source(root, count=2000, seed=2026, workers=8):
    root = Path(root).resolve()
    package = root / 'Dataset/COCO/acv-coco6/acv-coco6'
    annotation = package / 'data/processed/coco6/train6.json'
    data = json.loads(annotation.read_text())
    selected = random.Random(seed).sample(sorted(data['images'], key=lambda x: x['id']), count)
    selected_ids = {im['id'] for im in selected}
    heldout_ids = set()
    for split in ('dev', 'eval', 'probe'):
        split_data = json.loads((package / f'data/processed/coco6/splits/{split}.json').read_text())
        heldout_ids.update(im['id'] for im in split_data['images'])
    assert not selected_ids & heldout_ids, 'Source training and held-out images overlap'
    by_category = {c['id']: NATIVE_BY_NAME[c['name']] for c in data['categories']}
    annotations = {i: [] for i in selected_ids}
    for ann in data['annotations']:
        if ann['image_id'] in annotations and not ann.get('iscrowd', 0):
            annotations[ann['image_id']].append(dict(bbox=ann['bbox'], native_class=by_category[ann['category_id']]))
    output = root / f'outputs/step4_yoo/source_train{count}_seed{seed}'
    images = output / 'images'
    images.mkdir(parents=True, exist_ok=True)
    recipe = dict(count=count, seed=seed, train6_sha256=digest(annotation),
                  selected_image_ids=[im['id'] for im in selected], source_split='train2017')
    manifest_path = output / 'manifest.json'
    existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if existing:
        assert existing['recipe'] == recipe, 'Source manifest changed; choose a new version'
        previous = {r['file_name']: r['sha256'] for r in existing['images']}
    else:
        previous = {}

    def fetch(im):
        name = im['file_name']
        assert Path(name).name == name and name.endswith('.jpg')
        target = images / name
        url = 'https://s3.amazonaws.com/images.cocodataset.org/train2017/' + name
        if not target.exists():
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(url, timeout=45) as response:
                        content = response.read()
                    temporary = target.with_suffix('.jpg.download')
                    temporary.write_bytes(content)
                    with Image.open(temporary) as picture:
                        assert picture.size == (im['width'], im['height'])
                        picture.verify()
                    temporary.replace(target)
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(1 + attempt)
        with Image.open(target) as picture:
            assert picture.size == (im['width'], im['height'])
            picture.verify()
        checksum = digest(target)
        if name in previous:
            assert checksum == previous[name], f'Source image changed: {name}'
        return dict(id=im['id'], file_name=name, width=im['width'], height=im['height'],
                    sha256=checksum, url=url, annotations=annotations[im['id']])

    print(f'Preparing {count} clean train2017 source images (separate cache)...', flush=True)
    rows = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(fetch, im): im['id'] for im in selected}
        for future in as_completed(pending):
            row = future.result()
            rows[row['id']] = row
            if len(rows) % 100 == 0 or len(rows) == count:
                print(f'Source images verified: {len(rows)}/{count}', flush=True)
    manifest = dict(recipe=recipe, images=[rows[im['id']] for im in selected],
                    note='Source-only GT for six traffic classes; no target labels enter adaptation.')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print('Source manifest:', manifest_path, flush=True)
    return manifest_path


if __name__ == '__main__':
    prepare_source(Path(__file__).resolve().parents[1])
