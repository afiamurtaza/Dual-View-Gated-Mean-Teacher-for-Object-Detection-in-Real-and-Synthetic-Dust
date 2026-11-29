"""Step 1 (offline part): where is the headroom on real XWOD sand/dust?

Reads the saved R11 predictions in outputs/final_v1 (read-only); no model is run.
  A  AP50 per arm, overall and per fold
  B  AP50 per class and per object size
  C  error breakdown at a score threshold (misses by size/class, false-positive causes)
  D  AP50 by estimated-transmission tertile (does restoration help on denser images?)
  E  offline teacher fusion of raw and restored predictions (NMS / WBF)
  F  pseudo-label precision / recall vs threshold (what the teacher would hand the student)
  G  AP50 in the first vs second half of the stream (does online learning accumulate?)
Writes outputs/dvg_mt/step1/offline_diagnostics.json.
"""
from collections import Counter, defaultdict
import numpy as np

from rd_common import (ADAPTIVE_ARMS, FINAL, FOLDS, FROZEN_ARMS, NAMES, OUT, SEEDS, SIZE_RANGES, coco_ap50, gt,
                       iou, match, preds, read, save, size_of, stream_order)

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def load_arms():
    arms = {a: {None: preds(a)} for a in FROZEN_ARMS}
    for a in ADAPTIVE_ARMS:
        arms[a] = {s: preds(a, s) for s in SEEDS}
    return arms


def ap_arm(g, runs, **kw):
    vals = [coco_ap50(g, d, **kw) for d in runs.values()]
    return dict(mean=float(np.mean(vals)), per_seed=vals) if len(vals) > 1 else dict(mean=vals[0])


# ----------------------------------------------------------------- E fusion
def fuse(view_dets, method='wbf', iou_thr=0.55):
    """Fuse detections from several views of the same images (XWOD class ids, xywh)."""
    import torch
    from torchvision.ops import batched_nms
    V = len(view_dets)
    by = defaultdict(list)
    for v, dets in enumerate(view_dets):
        for d in dets:
            by[d['image_id']].append((v, d))
    out = []
    for i, items in by.items():
        if method == 'nms':
            b = torch.tensor([[d['bbox'][0], d['bbox'][1], d['bbox'][0]+d['bbox'][2], d['bbox'][1]+d['bbox'][3]]
                              for _, d in items], dtype=torch.float32)
            s = torch.tensor([d['score'] for _, d in items])
            c = torch.tensor([d['category_id'] for _, d in items])
            for k in batched_nms(b, s, c, iou_thr).tolist():
                out.append(dict(items[k][1]))
            continue
        for c in {d['category_id'] for _, d in items}:
            cand = sorted([(v, d) for v, d in items if d['category_id'] == c], key=lambda x: -x[1]['score'])
            clusters = []                       # [fused_box, members]
            for v, d in cand:
                hit = None
                if clusters:
                    m = iou([d['bbox']], [cl[0] for cl in clusters])[0]
                    j = int(m.argmax())
                    if m[j] >= iou_thr:
                        hit = j
                if hit is None:
                    clusters.append([list(d['bbox']), [(v, d)]])
                else:
                    cl = clusters[hit]; cl[1].append((v, d))
                    w = np.array([x['score'] for _, x in cl[1]])
                    cl[0] = list((np.array([x['bbox'] for _, x in cl[1]])*w[:, None]).sum(0)/w.sum())
            for box, members in clusters:
                best = {}
                for v, d in members:                 # one vote per view
                    best[v] = max(best.get(v, 0.), d['score'])
                out.append(dict(image_id=i, category_id=c, bbox=[float(x) for x in box],
                                score=float(sum(best.values())/V)))
    return out


# ----------------------------------------------------------------- F pseudo-label quality
def pr_curve(g, dets, ids):
    rows = []
    for th in THRESHOLDS:
        G, D = match(g, dets, th, ids)
        tp = sum(d['tp'] for d in D)
        rows.append(dict(threshold=th, labels=len(D), precision=tp/max(len(D), 1),
                         recall=sum(x['matched'] for x in G)/max(len(G), 1)))
    return rows


def main():
    g = gt(); folds = read(FOLDS)['folds']; arms = load_arms()
    all_ids = [im['id'] for im in g['images']]
    cls = {c['id']: c['name'] for c in g['categories']}
    res = {}

    # A ---------------------------------------------------------------
    res['A_ap50'] = {a: {'all': ap_arm(g, r), **{f: ap_arm(g, r, ids=ids) for f, ids in folds.items()}}
                     for a, r in arms.items()}

    # B ---------------------------------------------------------------
    gt_sizes = Counter(size_of(a['area']) for a in g['annotations'])
    focus = ['frozen_raw', 'frozen_frontend_channel', 'generic_ts', 'rtt_channel']
    res['B_gt_counts'] = dict(by_size=dict(gt_sizes),
                              by_class=dict(Counter(cls[a['category_id']] for a in g['annotations'])))
    res['B_by_size'] = {a: {s: ap_arm(g, arms[a], area=s)['mean'] for s in SIZE_RANGES} for a in focus}
    res['B_by_class'] = {}
    for a in focus:
        per = [coco_ap50(g, d, per_class=True) for d in arms[a].values()]
        res['B_by_class'][a] = {cls[c]: float(np.nanmean([p.get(c, np.nan) for p in per])) for c in cls}

    # C ---------------------------------------------------------------
    res['C_errors'] = {}
    for a in focus:
        d = next(iter(arms[a].values()))         # frozen arm, or seed 2026
        for th in (0.5, 0.7):
            G, D = match(g, d, th)
            miss_size = {s: 1 - np.mean([x['matched'] for x in G if size_of(x['area']) == s]) for s in SIZE_RANGES}
            miss_cls = {cls[c]: 1 - np.mean([x['matched'] for x in G if x['category_id'] == c]) for c in cls}
            res['C_errors'][f'{a}@{th}'] = dict(
                recall=float(np.mean([x['matched'] for x in G])), detections=len(D),
                precision=float(np.mean([x['tp'] for x in D])) if D else 0.,
                miss_rate_by_size={k: float(v) for k, v in miss_size.items()},
                miss_rate_by_class={k: float(v) for k, v in miss_cls.items()},
                false_positive_causes=dict(Counter(x['cause'] for x in D if not x['tp'])))

    # D ---------------------------------------------------------------
    stats = {r['image_id']: r for r in read(FINAL/'frozen_frontend_channel/xwod_sand_dust/restoration_stats.json')}
    t = np.array([stats[i]['mean_t'] for i in all_ids])
    cuts = np.quantile(t, [1/3, 2/3])
    tert = {'dense (low t)': [i for i, v in zip(all_ids, t) if v <= cuts[0]],
            'middle': [i for i, v in zip(all_ids, t) if cuts[0] < v <= cuts[1]],
            'light (high t)': [i for i, v in zip(all_ids, t) if v > cuts[1]]}
    res['D_tertiles'] = dict(cuts=cuts.tolist(), sizes={k: len(v) for k, v in tert.items()},
                             ap50={a: {k: ap_arm(g, r, ids=v)['mean'] for k, v in tert.items()}
                                   for a, r in arms.items()})
    ratios = np.array([stats[i]['ratios'] for i in all_ids if stats[i]['ratios'] is not None])
    res['D_estimator'] = dict(mean_t_quantiles=np.quantile(t, [0, .25, .5, .75, 1]).tolist(),
                              ratio_rgb_mean=ratios.mean(0).tolist(),
                              fallback=sum(stats[i]['fallback'] is not None for i in all_ids))

    # E ---------------------------------------------------------------
    raw, ch = arms['frozen_raw'][None], arms['frozen_frontend_channel'][None]
    sh, en = arms['frozen_frontend_shared'][None], arms['frozen_frontend_enhance'][None]
    fusions = {'raw+channel WBF': fuse([raw, ch]), 'raw+channel NMS.5': fuse([raw, ch], 'nms', .5),
               'raw+channel NMS.6': fuse([raw, ch], 'nms', .6), 'raw+enhance WBF': fuse([raw, en]),
               'raw+channel+shared+enhance WBF': fuse([raw, ch, sh, en]),
               'raw+all NMS.5': fuse([raw, ch, sh, en], 'nms', .5)}
    res['E_fusion_ap50'] = {k: {'all': coco_ap50(g, d), **{f: coco_ap50(g, d, ids=ids) for f, ids in folds.items()}}
                            for k, d in fusions.items()}

    # F ---------------------------------------------------------------
    teachers = {'frozen_raw': raw, 'frozen_frontend_channel': ch, 'frozen_frontend_enhance': en,
                'raw+channel WBF': fusions['raw+channel WBF'], 'raw+channel NMS.5': fusions['raw+channel NMS.5']}
    res['F_pseudo_pr'] = {k: {'all': pr_curve(g, d, all_ids), **{f: pr_curve(g, d, ids) for f, ids in folds.items()}}
                          for k, d in teachers.items()}
    res['F_recall_by_class_at'] = {}
    for th in (0.5, 0.7):
        for k in ('frozen_raw', 'frozen_frontend_channel'):
            G, _ = match(g, teachers[k], th)
            res['F_recall_by_class_at'][f'{k}@{th}'] = {
                cls[c]: float(np.mean([x['matched'] for x in G if x['category_id'] == c])) for c in cls}

    # G ---------------------------------------------------------------
    order = stream_order(); half = len(order)//2
    halves = {'first half': order[:half], 'second half': order[half:]}
    res['G_stream_halves'] = {a: {k: ap_arm(g, r, ids=v)['mean'] for k, v in halves.items()} for a, r in arms.items()}

    save(OUT/'step1/offline_diagnostics.json', res)
    report(res)


def report(res):
    p = print
    p('\nA  AP50 (adaptive = mean of 3 seeds)')
    p(f'{"arm":24s} {"all":>6s} {"fold A":>7s} {"fold B":>7s}')
    for a, r in res['A_ap50'].items():
        p(f'{NAMES[a]:24s} {r["all"]["mean"]:6.2f} {r["A"]["mean"]:7.2f} {r["B"]["mean"]:7.2f}')
    p('\nB  GT counts', res['B_gt_counts'])
    p('B  AP50 by size')
    for a, r in res['B_by_size'].items():
        p(f'  {NAMES[a]:22s}', {k: round(v, 1) for k, v in r.items()})
    p('B  AP50 by class')
    for a, r in res['B_by_class'].items():
        p(f'  {NAMES[a]:22s}', {k: round(v, 1) for k, v in r.items()})
    p('\nC  errors')
    for k, r in res['C_errors'].items():
        p(f'  {k:32s} R={r["recall"]:.3f} P={r["precision"]:.3f} n={r["detections"]} miss/size=',
          {s: round(v, 2) for s, v in r['miss_rate_by_size'].items()}, 'FP=', r['false_positive_causes'])
    p('\nD  t tertiles', res['D_tertiles']['cuts'], res['D_tertiles']['sizes'], res['D_estimator'])
    for a, r in res['D_tertiles']['ap50'].items():
        p(f'  {NAMES[a]:22s}', {k: round(v, 1) for k, v in r.items()})
    p('\nE  fusion AP50')
    for k, r in res['E_fusion_ap50'].items():
        p(f'  {k:34s} all={r["all"]:.2f} A={r["A"]:.2f} B={r["B"]:.2f}')
    p('\nF  pseudo-label P/R (all images)')
    for k, r in res['F_pseudo_pr'].items():
        p(f'  {k:26s}', '  '.join(f'{x["threshold"]}: P={x["precision"]:.2f} R={x["recall"]:.2f}' for x in r['all']))
    for k, r in res['F_recall_by_class_at'].items():
        p(f'  recall by class {k:32s}', {c: round(v, 2) for c, v in r.items()})
    p('\nG  stream halves')
    for a, r in res['G_stream_halves'].items():
        p(f'  {NAMES[a]:22s}', {k: round(v, 2) for k, v in r.items()})


if __name__ == '__main__':
    main()
