"""Fast paired scene bootstrap for COCO AP50 (AP at IoU 0.5, area all, 100 detections).

COCOeval.evaluate() runs once per method on the full scene set. Each resample re-indexes the cached
per-image evaluation records (duplicates kept, so a scene drawn twice counts twice, exactly as fresh
image ids would) and runs only accumulate(). `check_against_official` compares this with a fresh
official COCOeval on duplicated, re-numbered images.
"""
import contextlib
import copy
import io
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def _coco(gt):
    c = COCO()
    c.dataset = dict(info={}, licenses=[], images=gt['images'], annotations=gt['annotations'], categories=gt['categories'])
    with contextlib.redirect_stdout(io.StringIO()):
        c.createIndex()
    return c


class CachedEval:
    def __init__(self, gt, dets):
        self.gt = gt
        self.ids = [im['id'] for im in gt['images']]
        self.pos = {i: n for n, i in enumerate(self.ids)}
        with contextlib.redirect_stdout(io.StringIO()):
            c = _coco(gt)
            r = c.loadRes(copy.deepcopy(dets)) if dets else COCO()
            e = COCOeval(c, r, 'bbox')
            e.params.imgIds = list(self.ids)
            e.evaluate()
        # COCOeval sorts/uniquifies imgIds internally; evalImgs are indexed in THAT order.
        self.ids = [int(i) for i in e.params.imgIds]
        self.pos = {i: n for n, i in enumerate(self.ids)}
        self.e = e
        self.K, self.A, self.I = len(e.params.catIds), len(e.params.areaRng), len(self.ids)
        self.empty = not dets
        # Per (class, image) arrays for IoU 0.5, area 'all', maxDets 100: exactly the inputs of accumulate().
        self.rec_thrs = e.params.recThrs
        self.cells = []
        for k in range(self.K):
            row = []
            for i in range(self.I):
                ev = e.evalImgs[k*self.A*self.I + 0*self.I + i]
                if ev is None:
                    row.append(None); continue
                order = np.argsort(-np.asarray(ev['dtScores']), kind='mergesort')[:100]
                row.append((np.asarray(ev['dtScores'])[order], ev['dtMatches'][0, order] != 0,
                            ev['dtIgnore'][0, order].astype(bool), int(np.count_nonzero(ev['gtIgnore'] == 0))))
            self.cells.append(row)

    def ap50(self, sample=None):
        """Vectorised replica of COCOeval.accumulate for AP50 (verified by check_against_official)."""
        if self.empty:
            return 0.
        idx = range(self.I) if sample is None else [self.pos[i] for i in sample]
        aps = []
        for row in self.cells:
            parts = [row[i] for i in idx if row[i] is not None]
            if not parts:
                continue
            npig = sum(p[3] for p in parts)
            if npig == 0:
                continue
            scores = np.concatenate([p[0] for p in parts])
            inds = np.argsort(-scores, kind='mergesort')
            dtm = np.concatenate([p[1] for p in parts])[inds]
            dtig = np.concatenate([p[2] for p in parts])[inds]
            tp = np.cumsum(dtm & ~dtig).astype(float)
            fp = np.cumsum(~dtm & ~dtig).astype(float)
            q = np.zeros(len(self.rec_thrs))
            if len(tp):
                rc = tp/npig
                pr = tp/(fp + tp + np.spacing(1))
                pr = np.maximum.accumulate(pr[::-1])[::-1]
                ri = np.searchsorted(rc, self.rec_thrs, side='left')
                valid = ri < len(pr)
                q[valid] = pr[ri[valid]]
            aps.append(q.mean())
        return float(np.mean(aps)) if aps else 0.

    def ap50_slow(self, sample=None):
        if self.empty:
            return 0.
        sample = self.ids if sample is None else sample
        idx = [self.pos[i] for i in sample]
        e = self.e
        records = [e.evalImgs[k*self.A*self.I + a*self.I + i] for k in range(self.K) for a in range(self.A) for i in idx]
        p = copy.copy(e.params)
        p.imgIds = list(range(len(idx)))
        saved = (e.params, e._paramsEval, e.evalImgs)
        e.params, e._paramsEval, e.evalImgs = p, copy.copy(p), records
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                e.accumulate()
        finally:
            e.params, e._paramsEval, e.evalImgs = saved
        prec = e.eval['precision'][0, :, :, 0, 2]   # IoU 0.5, all recall, all classes, area all, 100 dets
        valid = prec[prec > -1]
        return float(valid.mean()) if valid.size else 0.


def official_ap50(gt, dets, sample):
    info = {im['id']: im for im in gt['images']}
    by_a, by_d = {}, {}
    for a in gt['annotations']: by_a.setdefault(a['image_id'], []).append(a)
    for d in dets: by_d.setdefault(d['image_id'], []).append(d)
    images, anns, out, aid = [], [], [], 1
    for new, old in enumerate(sample):
        images.append({**info[old], 'id': new})
        for a in by_a.get(old, []):
            anns.append({**a, 'id': aid, 'image_id': new}); aid += 1
        out += [{**d, 'image_id': new} for d in by_d.get(old, [])]
    with contextlib.redirect_stdout(io.StringIO()):
        c = _coco(dict(images=images, annotations=anns, categories=gt['categories']))
        if not out:
            return 0.
        e = COCOeval(c, c.loadRes(out), 'bbox'); e.evaluate(); e.accumulate(); e.summarize()
    return float(e.stats[1])


def check_against_official(gt, dets, rng, n=3):
    fast = CachedEval(gt, dets)
    ids = fast.ids
    worst = abs(fast.ap50() - official_ap50(gt, dets, ids))
    for _ in range(n):
        s = list(rng.choice(ids, len(ids), replace=True))
        worst = max(worst, abs(fast.ap50(s) - official_ap50(gt, dets, s)))
    return worst


def paired(gt, dets_a, dets_b, resamples, rng):
    """Return point difference (AP50 points), 95% CI and P(diff <= 0); same resample for both methods."""
    A, B = CachedEval(gt, dets_a), CachedEval(gt, dets_b)
    point = 100*(A.ap50() - B.ap50())
    diffs = []
    for _ in range(resamples):
        s = list(rng.choice(A.ids, len(A.ids), replace=True))
        diffs.append(100*(A.ap50(s) - B.ap50(s)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(point=float(point), ci95=[float(lo), float(hi)], p_le_0=float(np.mean(np.asarray(diffs) <= 0)),
                resamples=resamples)
