"""Shared helpers for the DVG-MT (real-dust, XWOD) study (Step 5).

It READS the earlier design's results in outputs/final_v1 (read-only), the configs in configs/ and the data
in Dataset/, and only WRITES to outputs/dvg_mt/ (results) and outputs/report_figures/ (figures).
"""
from pathlib import Path
import contextlib
import io
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]           # project root (this file is in scripts/)
MAIN_SCRIPTS = ROOT/'scripts'
FINAL = ROOT/'outputs/final_v1'                       # read-only
XWOD_GT = FINAL/'evaluator_only/xwod_sand_dust.json'
XWOD_META = FINAL/'xwod_streams/xwod_sand_dust.meta.csv'
MANIFEST = ROOT/'Dataset/XWOD/xwod_curated_v1/metadata/manifest.json'
CONFIGS = ROOT/'configs'                              # all configs live in the top-level configs/
FOLDS = CONFIGS/'folds_v1.json'
OUT = ROOT/'outputs/dvg_mt'                           # DVG-MT results
FIGURES = ROOT/'outputs/report_figures'               # all report figures
SEEDS = (2026, 2027, 2028)
FROZEN_ARMS = ('frozen_raw', 'frozen_frontend_channel', 'frozen_frontend_shared', 'frozen_frontend_enhance')
ADAPTIVE_ARMS = ('generic_ts', 'rtt_enhance', 'rtt_shared', 'rtt_channel')
NAMES = {'frozen_raw': 'Frozen', 'frozen_frontend_channel': 'Front end (channel)',
         'frozen_frontend_shared': 'Front end (shared)', 'frozen_frontend_enhance': 'Front end (enhance)',
         'generic_ts': 'Generic MT', 'rtt_enhance': 'RT-Enhance', 'rtt_shared': 'RT-Shared',
         'rtt_channel': 'RT-Channel'}
SIZE_RANGES = {'small': (0, 32**2), 'medium': (32**2, 96**2), 'large': (96**2, 1e10)}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def save(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    assert any(d in p.resolve().parents for d in (OUT, FIGURES)), f'refusing to write outside outputs/dvg_mt or outputs/report_figures: {p}'
    p.write_text(json.dumps(obj, indent=2), encoding='utf-8')


def main_import():
    """Make the main project's modules importable (read-only use)."""
    if str(MAIN_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(MAIN_SCRIPTS))


def gt():
    return read(XWOD_GT)


def stream_order():
    import csv
    with XWOD_META.open(newline='') as f:
        return [int(r['image_id']) for r in csv.DictReader(f)]


def preds(arm, seed=None, role='student_input'):
    folder = FINAL/arm/'xwod_sand_dust'
    if seed is not None:
        folder = folder/f'seed{seed}'
    return read(folder/f'predictions_{role}.json')


def subset_gt(g, ids):
    ids = set(ids)
    return dict(g, images=[im for im in g['images'] if im['id'] in ids],
                annotations=[a for a in g['annotations'] if a['image_id'] in ids])


def coco_ap50(g, dets, ids=None, area=None, per_class=False):
    """AP at IoU 0.5 with pycocotools (all IoU thresholds computed, IoU=.5 read out)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if ids is not None:
        g = subset_gt(g, ids); keep = set(ids); dets = [d for d in dets if d['image_id'] in keep]
    if not dets:
        return 0.0 if not per_class else {}
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO(); c.dataset = g; c.createIndex()
        d = c.loadRes([dict(x) for x in dets])
        e = COCOeval(c, d, 'bbox')
        if area is not None:
            e.params.areaRng = [list(SIZE_RANGES[area])]; e.params.areaRngLbl = [area]
        e.evaluate(); e.accumulate()
    p = e.eval['precision'][0, :, :, 0, -1]          # IoU .5, recall, class, area, maxDets=100
    vals = {}
    for k, cid in enumerate(e.params.catIds):
        col = p[:, k]
        vals[cid] = float(col[col > -1].mean()) if (col > -1).any() else float('nan')
    if per_class:
        return {c: 100*v for c, v in vals.items()}
    v = [x for x in vals.values() if not np.isnan(x)]
    return 100*float(np.mean(v)) if v else float('nan')


def iou(a, b):
    """a: (n,4) xywh, b: (m,4) xywh -> (n,m)."""
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    ax2, ay2 = a[:, 0]+a[:, 2], a[:, 1]+a[:, 3]; bx2, by2 = b[:, 0]+b[:, 2], b[:, 1]+b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2) - np.maximum(a[:, None, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2) - np.maximum(a[:, None, 1], b[:, 1]), 0, None)
    inter = iw*ih
    return inter/np.maximum(a[:, 2:].prod(1)[:, None] + b[:, 2:].prod(1) - inter, 1e-9)


def match(g, dets, threshold, ids=None):
    """Class-aware greedy matching at IoU 0.5 of detections with score > threshold.
    Returns per-GT matched flags and per-detection TP flags, plus FP causes."""
    by_img = {}
    for a in g['annotations']:
        by_img.setdefault(a['image_id'], []).append(a)
    dby = {}
    for d in dets:
        if d['score'] > threshold:
            dby.setdefault(d['image_id'], []).append(d)
    ids = ids if ids is not None else [im['id'] for im in g['images']]
    gt_rows, det_rows = [], []
    for i in ids:
        G = by_img.get(i, []); D = sorted(dby.get(i, []), key=lambda d: -d['score'])
        used = np.zeros(len(G), bool)
        M = iou([d['bbox'] for d in D], [a['bbox'] for a in G]) if D and G else np.zeros((len(D), len(G)))
        for k, d in enumerate(D):
            same = [j for j in range(len(G)) if G[j]['category_id'] == d['category_id'] and not used[j] and M[k, j] >= .5]
            if same:
                j = max(same, key=lambda j: M[k, j]); used[j] = True
                det_rows.append(dict(image_id=i, tp=True, cause='tp', score=d['score']))
                continue
            best = M[k].max() if len(G) else 0.
            cause = ('duplicate' if any(M[k, j] >= .5 and used[j] and G[j]['category_id'] == d['category_id']
                                        for j in range(len(G))) else
                     'wrong_class' if any(M[k, j] >= .5 for j in range(len(G))) else
                     'poor_localisation' if best >= .1 else 'background')
            det_rows.append(dict(image_id=i, tp=False, cause=cause, score=d['score']))
        for j, a in enumerate(G):
            gt_rows.append(dict(image_id=i, category_id=a['category_id'], area=a['area'], matched=bool(used[j])))
    return gt_rows, det_rows


def size_of(area):
    return next(k for k, (lo, hi) in SIZE_RANGES.items() if lo <= area < hi)
