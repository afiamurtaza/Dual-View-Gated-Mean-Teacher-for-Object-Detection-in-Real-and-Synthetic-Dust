"""Dev-only COCO setup, an image-only loader, and a separate XWOD COCO export.

Frozen handoff files are read-only. Nothing here runs held-out eval/probe models.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import platform
import random
import shutil
import sys
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

SOURCE_CONFIG = 'COCO-Detection/faster_rcnn_R_50_FPN_1x.yaml'
SOURCE_URL = ('https://dl.fbaipublicfiles.com/detectron2/COCO-Detection/'
              'faster_rcnn_R_50_FPN_1x/137257794/model_final_b275ba.pkl')
CONDITIONS = ('clean', 'mild', 'moderate', 'severe')
XWOD_NAMES = ['person', 'car', 'truck', 'motorcycle', 'bus', 'bicycle']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path, algorithm='sha256'):
    digest = hashlib.new(algorithm)
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


@dataclass
class ProjectPaths:
    root: Path

    def __post_init__(self):
        self.root = Path(self.root).resolve()
        self.coco = self.root/'Dataset/COCO/acv-coco6/acv-coco6'
        self.processed = self.coco/'data/processed/coco6'
        self.clean = self.coco/'data/raw/coco/val2017'
        self.xwod = self.root/'Dataset/XWOD/xwod_curated_v1'
        self.xwod_export = self.root/'Dataset/XWOD/xwod_coco6_v1'
        self.output = self.root/'outputs/coco_readiness'
        self.dev_streams = self.output/'dev_streams_v1'
        self.class_map = self.coco/'configs/class_map.json'


def file_inventory(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(Path(root).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts}


def frozen_inventory(paths):
    return {'coco': file_inventory(paths.coco), 'xwod': file_inventory(paths.xwod)}


# Files that may change after the freeze without affecting any result: documentation (moved, edited or
# archived) and Python source (comment or path edits). Data files (images, labels, JSON, CSV, YAML, split
# and stream lists) must still match their recorded SHA-256 exactly.
TOLERATED_SUFFIXES = ('.md', '.py')


def same_frozen_data(before, after):
    """True if every frozen DATA file is unchanged; prints, but tolerates, doc and code-comment changes."""
    ok, notes = True, []
    for part in sorted(set(before) | set(after)):
        b, a = before.get(part, {}), after.get(part, {})
        for rel in sorted(set(b) | set(a)):
            if b.get(rel) == a.get(rel):
                continue
            kind = 'missing' if rel not in a else 'new' if rel not in b else 'changed'
            if rel.endswith(TOLERATED_SUFFIXES):
                notes.append(f'{part}/{rel} ({kind}; documentation or code, tolerated)')
            else:
                ok = False
                notes.append(f'{part}/{rel} ({kind}; DATA FILE)')
    for n in notes:
        print('frozen-file check:', n)
    return ok


def verify_frozen(paths, before):
    after = frozen_inventory(paths)
    require(same_frozen_data(before, after), 'An immutable handoff or curated XWOD data file changed during setup')
    return {'unchanged': True, 'files_verified': sum(len(v) for v in after.values())}


def publish_directory(staging, destination):
    """Content-addressed reuse, without overwriting a changed derivative."""
    staging, destination = Path(staging), Path(destination)
    hashes = file_inventory(staging)
    save(staging/'artifact_sha256.json', hashes)
    if destination.exists():
        recorded = read(destination/'artifact_sha256.json')
        actual = file_inventory(destination); actual.pop('artifact_sha256.json', None)
        require(recorded == actual == hashes, f'{destination} differs. Choose a new output version.')
        return True
    staging.rename(destination)
    return False


def preflight(paths):
    require(paths.class_map.is_file(), 'Cannot locate the supplied COCO package')
    mapping = read(paths.class_map)['classes']
    require({r['project_id']: r['name'] for r in mapping} ==
            {1: 'person', 2: 'car', 3: 'truck', 4: 'bus', 5: 'motorcycle', 6: 'bicycle'},
            'Unexpected project class mapping')
    splits = {s: read(paths.processed/'splits'/f'{s}.json') for s in ('dev', 'eval', 'probe')}
    ids = {s: {r['id'] for r in d['images']} for s, d in splits.items()}
    require([len(ids[s]) for s in ('dev', 'eval', 'probe')] == [95, 92, 47], 'Unexpected frozen split sizes')
    require(not (ids['dev'] & ids['eval'] or ids['dev'] & ids['probe'] or ids['eval'] & ids['probe']),
            'Frozen split image IDs overlap')
    counts = {}
    for s, data in splits.items():
        for im in data['images']:
            with Image.open(paths.clean/im['file_name']) as img:
                require(img.size == (im['width'], im['height']), 'Image geometry mismatch')
                img.verify()
        counts[s] = len(data['images'])
    manifest = list(csv.DictReader((paths.processed/'synth_manifest.csv').open(encoding='utf-8')))
    require(len(manifest) == 561, 'Unexpected synthetic manifest length')
    for item in manifest:
        require(sha(paths.processed/item['file'], 'sha1') == item['sha1'], 'Synthetic image hash mismatch')
    for s in ('dev', 'eval'):
        for severity in CONDITIONS[1:]:
            synthetic = read(paths.processed/'synth'/s/(severity+'.json'))
            require(synthetic['annotations'] == splits[s]['annotations'], 'Synthetic annotations changed geometry')
            require({im['id'] for im in synthetic['images']} == ids[s], 'Synthetic split membership changed')
    return dict(split_images=counts, synthetic_files_hash_verified=len(manifest),
                train_images_local=(paths.coco/'data/raw/coco/train2017').exists(),
                project_class_map=mapping, final_eval_inference_run=False)


def create_dev_streams(paths, seed=2026, batch_size=4):
    """New development-only files. Frozen eval streams are never regenerated."""
    dev = read(paths.processed/'splits/dev.json')
    image_by_id = {im['id']: im for im in dev['images']}
    order = sorted(image_by_id)
    random.Random(seed).shuffle(order)
    adaptation, retention = order[:63], order[63:]
    require(len(adaptation) == 63 and len(retention) == 32, 'This recipe expects the frozen 95-image dev pool')
    def clean(i, phase):
        return dict(image_id=i, path='val2017/'+image_by_id[i]['file_name'], phase=phase, severity='clean')
    def dusty(i, sev):
        return dict(image_id=i, path=f'synth/dev/{sev}/'+image_by_id[i]['file_name'], phase='dust', severity=sev)
    streams = {'streamA_clean': [clean(i, 'clean') for i in adaptation],
               'probe_retention': [clean(i, 'retention') for i in retention]}
    for sev in CONDITIONS[1:]:
        streams['streamA_'+sev] = [dusty(i, sev) for i in adaptation]
        streams['cdc_'+sev] = ([clean(i, 'clear1') for i in retention[:16]] +
                               [dusty(i, sev) for i in adaptation] +
                               [clean(i, 'clear2') for i in retention[16:]])
    paths.dev_streams.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.coco-dev-', dir=paths.dev_streams.parent) as td:
        staging = Path(td)/'streams'; staging.mkdir()
        for name, rows in streams.items():
            require(len({r['image_id'] for r in rows}) == len(rows), f'Repeated scene in {name}')
            for n, r in enumerate(rows):
                r['sample_id'] = f'frame_{n:06d}'
                target = resolve_image_token(r['path'], paths.clean, paths.processed)
                require(target.is_file(), f'Missing dev image: {target}')
            (staging/(name+'.txt')).write_text(''.join(r['path']+'\n' for r in rows), encoding='utf-8')
            with (staging/(name+'.meta.csv')).open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, ['sample_id', 'image_id', 'path', 'phase', 'severity'])
                writer.writeheader(); writer.writerows(rows)
        meta = dict(recipe='dev-only-63-adaptation-32-retention-v1', source_split='dev', seed=seed,
                    batch_size=batch_size, adaptation_ids=adaptation, retention_ids=retention,
                    dev_json_sha256=sha(paths.processed/'splits/dev.json'),
                    lengths={name: len(rows) for name, rows in streams.items()},
                    note='Only .txt image paths reach adaptation. .meta.csv and this JSON are evaluator-only.')
        save(staging/'meta.json', meta)
        reused = publish_directory(staging, paths.dev_streams)
    return dict(directory=str(paths.dev_streams), lengths=meta['lengths'], reused=reused)


def relabel_coco_to_xwod(data):
    """Change category encoding only; preserve image membership and every box."""
    categories = data['categories']
    require(len(categories) == 6 and {c['name'] for c in categories} == set(XWOD_NAMES),
            'Expected exactly the six named traffic categories')
    require(len({c['id'] for c in categories}) == 6, 'Repeated source category IDs')
    by_name = {name: i for i, name in enumerate(XWOD_NAMES)}
    remap = {c['id']: by_name[c['name']] for c in categories}
    result = dict(data)
    result['categories'] = sorted([dict(c, id=remap[c['id']]) for c in categories], key=lambda c:c['id'])
    result['annotations'] = [dict(a, category_id=remap[a['category_id']]) for a in data['annotations']]
    require(result['images'] == data['images'], 'Relabeling changed image membership')
    for original, converted in zip(data['annotations'], result['annotations']):
        require({k:v for k,v in original.items() if k!='category_id'} ==
                {k:v for k,v in converted.items() if k!='category_id'}, 'Relabeling changed annotation geometry')
    return result


def export_coco_xwod_labels(paths, include_train=True):
    """Separate annotation-only derivative. Read original pixels from the handoff."""
    destination = paths.output/'coco_xwod_labels_v1'
    files = [Path('splits')/(s+'.json') for s in ('dev','eval','probe')]
    files += [Path('synth')/s/(severity+'.json') for s in ('dev','eval') for severity in CONDITIONS[1:]]
    if include_train:
        files += [Path('train6.json'), Path('val6_all.json')]
    source_hashes = {f.as_posix():sha(paths.processed/f) for f in files}
    # Space for compact annotation JSONs plus a 64-MiB reserve; no image copies.
    required_bytes = sum((paths.processed/f).stat().st_size for f in files)*2 + 64*1024**2
    require(shutil.disk_usage(paths.root).free > required_bytes,
            'Insufficient free space for the derived annotations; run this export on Kaggle.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.coco-labels-', dir=destination.parent) as td:
        stage=Path(td)/'labels';stage.mkdir();counts={}
        for f in files:
            data=relabel_coco_to_xwod(read(paths.processed/f))
            target=stage/f;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(json.dumps(data,separators=(',',':'),ensure_ascii=False)+'\n',encoding='utf-8')
            counts[f.as_posix()]={'images':len(data['images']),'boxes':len(data['annotations'])}
        save(stage/'label_mapping.json', dict(label_space='xwod_0_based',
            categories=[{'id':i,'name':name} for i,name in enumerate(XWOD_NAMES)],
            source_coco_project_to_xwod={1:0,2:1,3:2,4:4,5:3,6:5},
            coco80_prediction_to_xwod={0:0,2:1,7:2,3:3,5:4,1:5},
            fine_tuned6_prediction_to_xwod={0:0,1:1,2:2,3:4,4:3,5:5}))
        save(stage/'provenance.json',dict(recipe='coco-to-existing-xwod-class-order-v1',
             source_json_sha256=source_hashes, counts=counts, image_bytes_modified=False,
             split_membership_modified=False, boxes_modified=False, model_head_modified=False))
        reused=publish_directory(stage,destination)
    require(all(sha(paths.processed/f)==digest for f,digest in source_hashes.items()), 'Frozen COCO labels changed')
    return dict(output=str(destination), label_space='xwod_0_based', counts=counts,reused=reused)


def resolve_image_token(token, clean_root, processed_root):
    rel = Path(token)
    require(not rel.is_absolute() and '..' not in rel.parts, 'Unsafe stream path')
    if token.startswith('val2017/'):
        root, rel = Path(clean_root).resolve(), Path(token[len('val2017/'):])
    elif token.startswith('synth/dev/'):
        root = Path(processed_root).resolve()
    else:
        raise ValueError('Development loader accepts only clean tokens and synth/dev tokens')
    target = (root/rel).resolve()
    require(target.is_relative_to(root), 'Stream path escapes its image root')
    return target


def image_only_batches(manifest, clean_root, processed_root, allowed_manifest_dir, batch_size=4):
    """Read .txt plus image bytes only; expose BGR arrays and opaque step IDs.

    Labels, image filenames, severity, phase and generator parameters are not
    returned to the adaptation model. Evaluation metadata is a separate API.
    The remainder batch is retained rather than silently discarded.
    """
    manifest = Path(manifest).resolve()
    require(manifest.parent == Path(allowed_manifest_dir).resolve() and manifest.suffix == '.txt',
            'Use a generated development .txt stream, not final/evaluator metadata')
    require(batch_size == 4, 'The shared stream protocol uses batch size 4')
    import cv2
    lines = manifest.read_text(encoding='utf-8').splitlines()
    for start in range(0, len(lines), batch_size):
        images = []
        for token in lines[start:start+batch_size]:
            image = cv2.imread(str(resolve_image_token(token, clean_root, processed_root)), cv2.IMREAD_COLOR)
            require(image is not None and image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3,
                    'Could not load BGR uint8 image')
            images.append(image)
        yield {'images': images, 'sample_ids': [f'frame_{n:06d}' for n in range(start, start+len(images))]}


def export_xwod(paths, label_space='project'):
    """A new portable COCO-format derivative; preserve the existing YOLO export."""
    records = read(paths.xwod/'metadata/manifest.json')
    hashes = read(paths.xwod/'metadata/artifact_sha256.json')
    for rel, digest in hashes.items():
        require(sha(paths.xwod/rel) == digest, f'Curated XWOD was modified: {rel}')
    require(shutil.disk_usage(paths.root).free > 200*1024**2,
            'Need at least 200 MiB free before creating the separate XWOD export')
    require(label_space in ('project','xwod'), 'Unknown label space')
    categories = ([{'id':i,'name':name} for i,name in enumerate(XWOD_NAMES)] if label_space=='xwod'
                  else [{'id': c['project_id'], 'name': c['name']} for c in read(paths.class_map)['classes']])
    by_name = {c['name']: c['id'] for c in categories}
    remap = {i: by_name[name] for i, name in enumerate(XWOD_NAMES)}
    expected = {i:i for i in range(6)} if label_space=='xwod' else {0:1,1:2,2:3,3:5,4:4,5:6}
    require(remap == expected, 'Unexpected XWOD mapping')
    paths.xwod_export.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.xwod-coco-', dir=paths.xwod_export.parent) as td:
        stage = Path(td)/'export'; (stage/'images').mkdir(parents=True)
        images, annotations, provenance = [], [], []
        ann_id = 1
        for image_id, row in enumerate(sorted(records, key=lambda r: r['image_id']), 1):
            original = paths.xwod/row['image_path']
            file_name = original.name
            shutil.copy2(original, stage/'images'/file_name)
            require(sha(stage/'images'/file_name) == row['image_sha256'], 'Copied XWOD image changed')
            with Image.open(original) as im:
                require(im.size == (row['width'], row['height']), 'XWOD dimensions changed')
            images.append(dict(id=image_id, file_name=file_name, width=row['width'], height=row['height']))
            lines = (paths.xwod/row['label_path']).read_text(encoding='utf-8').splitlines()
            require(len(lines) == row['box_count'], 'XWOD box count changed')
            for line in lines:
                c, xc, yc, w, h = map(float, line.split())
                require(c.is_integer() and int(c) in remap, 'Invalid YOLO class')
                x, y, bw, bh = (xc-w/2)*row['width'], (yc-h/2)*row['height'], w*row['width'], h*row['height']
                require(all(math.isfinite(v) for v in (x,y,bw,bh)) and bw > 0 and bh > 0 and
                        min(x,y) >= -1e-7 and x+bw <= row['width']+1e-7 and y+bh <= row['height']+1e-7,
                        'Invalid converted COCO box')
                x, y = max(0., x), max(0., y)
                bw, bh = min(bw, row['width']-x), min(bh, row['height']-y)
                annotations.append(dict(id=ann_id, image_id=image_id, category_id=remap[int(c)],
                                        bbox=[x,y,bw,bh], area=bw*bh, iscrowd=0)); ann_id += 1
            provenance.append(dict(image_id=image_id, original_image_id=row['image_id'],
                weather=row['weather'], curated_split=row['split'], source_group=row['source_group'],
                leakage_group=row['leakage_group'], image_sha256=row['image_sha256'],
                label_sha256=row['label_sha256']))
        counts = {}
        selections = {'all': provenance,
                      'sand_dust_all': [r for r in provenance if r['weather']=='sand_dust'],
                      'haze_fog_all': [r for r in provenance if r['weather']=='haze_fog']}
        for weather in ('sand_dust','haze_fog'):
            for split in ('train','valid','test'):
                selections[weather+'_'+split] = [r for r in provenance if r['weather']==weather and r['curated_split']==split]
        for name, rows in selections.items():
            ids = {r['image_id'] for r in rows}; anns = [r for r in annotations if r['image_id'] in ids]
            data = dict(info={'description':'Curated XWOD; shared six-class COCO-format derivative'},
                        licenses=[], images=[r for r in images if r['id'] in ids], annotations=anns, categories=categories)
            save(stage/'annotations'/(name+'.json'), data)
            counts[name] = dict(images=len(ids), boxes=len(anns))
        save(stage/'provenance.json', dict(recipe='xwod-yolo-to-project-coco-v1',
            label_space=label_space,
            source='Dataset/XWOD/xwod_curated_v1', source_artifact_inventory_sha256=sha(paths.xwod/'metadata/artifact_sha256.json'),
            class_map_sha256=sha(paths.class_map), yolo_to_project_id=remap, images=provenance,
            counts=counts, evaluation_inference_run=False,
            main_protocol='COCO source to real XWOD: no supervised fitting or model selection on XWOD labels.'))
        reused = publish_directory(stage, paths.xwod_export)
    require(all(sha(paths.xwod/rel) == digest for rel,digest in hashes.items()), 'Original XWOD export changed')
    return dict(output=str(paths.xwod_export), counts=counts, reused=reused, source_unchanged=True)


def runtime_report():
    import torch, torchvision, detectron2
    from detectron2 import _C
    from torchvision.ops import nms
    require(torch.cuda.is_available(), 'A CUDA GPU is required for this baseline run')
    device = torch.device('cuda')
    boxes = torch.tensor([[0.,0.,10.,10.],[1.,1.,9.,9.]], device=device)
    kept = nms(boxes, torch.tensor([.9,.8], device=device), .5)
    require(kept.tolist() == [0], 'GPU torchvision NMS smoke test failed')
    return dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                detectron2=detectron2.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), compute_capability=list(torch.cuda.get_device_capability()),
                d2_auxiliary_extension=str(_C.__file__), cuda_nms_smoke_test=True)


def shared_evaluator(paths):
    spec = importlib.util.spec_from_file_location('teammate_coco_evaluator', paths.coco/'scripts/eval_source.py')
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode; sys.dont_write_bytecode = True
    try: spec.loader.exec_module(module)
    finally: sys.dont_write_bytecode = previous
    return module


def checkpoint(paths):
    folder = paths.output/'checkpoints'; folder.mkdir(parents=True, exist_ok=True)
    target = folder/'model_final_b275ba.pkl'; meta = folder/'source_checkpoint.json'
    if target.exists():
        require(meta.exists() and read(meta)['sha256'] == sha(target) and read(meta)['url'] == SOURCE_URL,
                'Existing source checkpoint has no matching download provenance')
        return target
    require(shutil.disk_usage(paths.root).free > 500*1024**2, 'Need 500 MiB free before downloading the source checkpoint')
    partial = folder/'model_final_b275ba.pkl.download'
    print('Downloading the official 80-class source checkpoint...', flush=True)
    urllib.request.urlretrieve(SOURCE_URL, partial)
    require(partial.stat().st_size > 100_000_000, 'Unexpectedly small checkpoint download')
    partial.rename(target)
    save(meta, dict(url=SOURCE_URL, sha256=sha(target), bytes=target.stat().st_size))
    return target


def reproduce_dev(paths, weights, device='cuda', label_space='project', label_root=None):
    """Fresh inference on dev only; verified own cached results can be reused."""
    import torch
    evaluator = shared_evaluator(paths)
    require(label_space in ('project','xwod'), 'Unknown label space')
    require(label_space!='xwod' or label_root is not None, 'XWOD-compatible COCO labels must be exported first')
    annotations=Path(label_root) if label_root is not None else paths.processed
    run = paths.output/('source_dev_xwod_ids_v1' if label_space=='xwod' else 'source_dev_v1')
    result_file = run/'results.json'
    inputs = dict(weights_sha256=sha(weights), class_map_sha256=sha(paths.class_map),
                  evaluator_sha256=sha(paths.coco/'scripts/eval_source.py'),
                  config=SOURCE_CONFIG, score_threshold=.05, num_classes=80, device=device,
                  label_space=label_space,
                  datasets={condition: sha(annotations/'splits/dev.json' if condition=='clean'
                            else annotations/'synth/dev'/(condition+'.json')) for condition in CONDITIONS})
    image_hashes = {}
    for condition in CONDITIONS:
        gt = annotations/'splits/dev.json' if condition=='clean' else annotations/'synth/dev'/(condition+'.json')
        image_root = paths.clean if condition=='clean' else paths.processed/'synth/dev'/condition
        image_hashes[condition] = {im['file_name']: sha(image_root/im['file_name']) for im in read(gt)['images']}
    inputs['dev_image_inventory_sha256'] = hashlib.sha256(json.dumps(image_hashes, sort_keys=True).encode()).hexdigest()
    if result_file.exists():
        old = read(result_file)
        require(old['inputs'] == inputs, 'Dev baseline inputs changed; use a new result version')
        artifacts = read(run/'artifact_sha256.json')
        require(file_inventory(run) == dict(artifacts, **{'artifact_sha256.json': sha(run/'artifact_sha256.json')}),
                'Saved dev baseline artifacts changed')
        return dict(reused=True, results=old, output=str(run))
    predictor, cfg = evaluator.build_predictor(SOURCE_CONFIG, str(weights), .05, device)
    require(cfg.MODEL.ROI_HEADS.NUM_CLASSES == 80, 'Source baseline must retain its 80-class head')
    if label_space=='xwod':
        name_to_xwod={name:i for i,name in enumerate(XWOD_NAMES)}
        remap={c['d2_coco80_index']:name_to_xwod[c['name']] for c in read(paths.class_map)['classes']}
    else:
        remap = evaluator.load_remap(paths.class_map)
    evaluator.check_coco80_indices(remap, paths.class_map)
    run.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.dev-baseline-', dir=run.parent) as td:
        stage = Path(td)/'results'; stage.mkdir()
        results = dict(inputs=inputs, runtime=runtime_report(), split='dev', datasets={}, final_eval_inference_run=False,
                       inference=dict(min_size_test=cfg.INPUT.MIN_SIZE_TEST, max_size_test=cfg.INPUT.MAX_SIZE_TEST,
                                      detections_per_image=cfg.TEST.DETECTIONS_PER_IMAGE))
        for condition in CONDITIONS:
            gt = annotations/'splits/dev.json' if condition=='clean' else annotations/'synth/dev'/(condition+'.json')
            image_root = paths.clean if condition=='clean' else paths.processed/'synth/dev'/condition
            print('Source baseline, DEV only:', condition, flush=True)
            with torch.inference_mode():
                detections = evaluator.run_detector(predictor, gt, image_root, remap)
            metrics = evaluator.coco_evaluate(gt, detections)
            require(metrics['n_images'] == 95, 'Dev evaluation covered the wrong images')
            save(stage/('dets_'+condition+'.json'), detections)
            results['datasets'][condition] = {k:v for k,v in metrics.items() if k!='summary_text'}
        reference = read(paths.coco/'results/kaggle/01_source_eval/source_dev.json')['datasets']
        results['reference_comparison'] = {c: dict(reproduced=results['datasets'][c]['mAP50'],
            reference=reference[c]['mAP50'], delta=results['datasets'][c]['mAP50']-reference[c]['mAP50']) for c in CONDITIONS}
        results['within_half_ap_point'] = all(abs(v['delta']) <= .005 for v in results['reference_comparison'].values())
        save(stage/'results.json', results)
        publish_directory(stage, run)
    return dict(reused=False, results=results, output=str(run))
