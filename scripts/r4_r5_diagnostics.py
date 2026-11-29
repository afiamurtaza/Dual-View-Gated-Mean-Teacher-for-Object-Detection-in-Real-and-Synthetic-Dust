"""Frozen-detector diagnostics; no adaptation (notebook: notebooks/Step2_Frozen_Diagnostics.ipynb).
The keys R4 and R5 in the saved summary are the two parts below.

R4  frozen detector on raw / channel-restored / shared-restored / enhanced / Level-0 dust / tint views,
    mild-moderate-severe dev (63 scenes): AP50, AP50-95, pseudo-label precision/recall at 0.7,
    paired bootstrap CIs, and the distribution of estimated RGB attenuation ratios r_c.
R5  per-box reliability of restored (channel) pseudo-labels on moderate+severe: in-box estimated
    transmission, clipped-pixel fraction and raw-restored disagreement vs correctness; AUROC and the
    declared go/no-go rule for the reliability-gate experiment (configs/rtt_v2_protocol.json, r5_go_no_go).
Ground truth is read only by these evaluator functions.

Usage:  python r4_r5_diagnostics.py run | report
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from coco_project import save, frozen_inventory, same_frozen_data  # noqa: E402
from yoo_reference import make_detector, make_input  # noqa: E402
from teacher_student import select_pseudo_labels  # noqa: E402
from diagnostics_a1_a3 import pseudo_quality, iou_matrix  # noqa: E402
from rtt_v2 import physics_restore, enhance_generic, student_view  # noqa: E402
from rtt_v2_experiment import Runner, GT_DIR, read  # noqa: E402
import fast_bootstrap as fb  # noqa: E402

OUT = ROOT/'outputs/r4_r5_diagnostics_v1'
CONDITIONS = ('mild', 'moderate', 'severe')
VIEWS = ('raw', 'channel', 'shared', 'enhance', 'dtl0', 'tint')
SEED = 2026
COMPARISONS = [('channel', 'raw'), ('shared', 'raw'), ('enhance', 'raw'), ('channel', 'shared'),
               ('channel', 'enhance'), ('shared', 'enhance'), ('dtl0', 'raw'), ('tint', 'raw'), ('dtl0', 'tint')]


def labels_of(inst, s):
    return select_pseudo_labels(inst, s['pseudo_label_confidence'], s['max_pseudo_labels_per_image'], s['min_box_side'])


def run():
    r = Runner(); s = r.base_settings
    before = frozen_inventory(r.paths)
    model, cfg = make_detector(ROOT); model.eval()
    for cond in CONDITIONS:
        folder = OUT/cond
        if (folder/'done.json').exists():
            continue
        dets = {v: [] for v in VIEWS}
        boxes = {v: {} for v in ('raw', 'channel')}   # raw score>=0.05 detections in native ids, for R5
        per_image, started = [], time.perf_counter()
        for n, (ids, images) in enumerate(r.batches(cond)):
            for j, (i, im) in enumerate(zip(ids, images)):
                restored, maps = physics_restore(im, r.l1, True, return_maps=True)
                key = lambda stream: np.random.default_rng(np.random.SeedSequence([SEED, n, 0, j, stream]))
                views = dict(raw=im, channel=restored, shared=physics_restore(im, r.l1, False), enhance=enhance_generic(im),
                             dtl0=student_view('dtl0', im, r.l0, key(8100), key(8200))[0],
                             tint=student_view('tint', im, r.l0, key(8100), key(8200))[0])
                for v, x in views.items():
                    with torch.no_grad():
                        inst = model([make_input(x, cfg)[0]])[0]['instances'].to('cpu')
                    dets[v].extend(r.to_dets(i, inst))
                    if v in boxes:
                        boxes[v][i] = dict(boxes=inst.pred_boxes.tensor.numpy().tolist(), scores=inst.scores.numpy().tolist(),
                                           classes=inst.pred_classes.numpy().tolist())
                t_mean = maps['t'].mean(axis=2)
                np.savez_compressed(folder/'maps'/f'{i}.npz', t=t_mean.astype(np.float16), clipped=maps['clipped'])
                per_image.append(dict(image_id=i, ratios_rgb=[float(x) for x in maps['ratios']], airlight_rgb=[float(x) for x in maps['airlight']],
                                      fallback=maps['fallback'], t_median=float(np.median(t_mean))))
            print(f'{cond} batch {n+1}', flush=True) if n % 4 == 3 else None
        for v in VIEWS:
            save(folder/f'predictions_{v}.json', dets[v])
        save(folder/'teacher_boxes.json', {v: {str(k): b for k, b in d.items()} for v, d in boxes.items()})
        save(folder/'per_image_estimates.json', per_image)
        save(folder/'done.json', dict(seconds=time.perf_counter()-started))
        print(f'{cond} done {time.perf_counter()-started:.0f}s', flush=True)
    assert same_frozen_data(before, frozen_inventory(r.paths))
    print('Frozen dataset files unchanged:', sum(map(len, before.values())))


def true_ratios():
    """Evaluator-side only: the generator's channel ratios (dust_levels.yaml), normalised to mean 1 like r_c."""
    import yaml
    cfg = yaml.safe_load((ROOT/'Dataset/COCO/acv-coco6/acv-coco6/configs/dust_levels.yaml').read_text(encoding='utf-8'))
    r = np.asarray(cfg['channel_ratio'], np.float32)
    return r/r.mean()


def run_true_ratio():
    """R4b diagnostic: estimated tau(x) and A, but the generator's TRUE channel ratios. Not a method (uses generator knowledge)."""
    from rtt_v2 import transmission, RESTORE_FLOOR
    from dust_validation import bgr_to_rgb, rgb_to_bgr
    r = Runner(); ratios = true_ratios()
    model, cfg = make_detector(ROOT); model.eval()
    for cond in CONDITIONS:
        path = OUT/cond/'predictions_channel_true_ratio.json'
        if path.exists(): continue
        dets = []
        for ids, images in r.batches(cond):
            for i, im in zip(ids, images):
                t, a, est = transmission(im, r.l1, False)          # shared t = exp(-tau)
                t_true = np.exp(np.log(t[..., :1]) * ratios[None, None, :]) if est['fallback_reason'] is None else t
                restored = rgb_to_bgr(np.clip((bgr_to_rgb(im) - a)/np.maximum(t_true, RESTORE_FLOOR) + a, 0, 1))
                with torch.no_grad():
                    dets.extend(r.to_dets(i, model([make_input(restored, cfg)[0]])[0]['instances'].to('cpu')))
        save(path, dets)
        print(f'true-ratio {cond} done', flush=True)


(OUT/'x').parent.mkdir(parents=True, exist_ok=True)
for c in CONDITIONS:
    (OUT/c/'maps').mkdir(parents=True, exist_ok=True)


def _match(pred_boxes, pred_classes, pred_scores, gts, native):
    """Class-aware greedy match at IoU 0.5; returns 1 correct / 0 incorrect / -1 crowd-ignored per prediction."""
    out = np.zeros(len(pred_boxes), int)
    for c in set(pred_classes):
        idx = [k for k in np.argsort(-np.asarray(pred_scores)) if pred_classes[k] == c]
        g = [x for x in gts if native[x['category_id']] == c]
        gb = np.array([[x['bbox'][0], x['bbox'][1], x['bbox'][0]+x['bbox'][2], x['bbox'][1]+x['bbox'][3]] for x in g]).reshape(-1, 4)
        crowd = np.array([x['iscrowd'] for x in g], bool); used = np.zeros(len(g), bool)
        ious = iou_matrix(np.asarray([pred_boxes[k] for k in idx]).reshape(-1, 4), gb)
        for row, k in enumerate(idx):
            cand = [j for j in range(len(g)) if not crowd[j] and not used[j] and ious[row, j] >= .5]
            if cand:
                used[max(cand, key=lambda j: ious[row, j])] = True; out[k] = 1
            elif any(crowd[j] and ious[row, j] >= .5 for j in range(len(g))):
                out[k] = -1
    return out


def auroc(score, positive):
    """P(score of a positive > score of a negative), ties count 1/2. positive = incorrect pseudo-label."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    pos, neg = score[positive], score[~positive]
    if not len(pos) or not len(neg): return float('nan')
    order = np.argsort(np.concatenate([pos, neg]), kind='mergesort')
    ranks = np.empty(len(order)); allv = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(allv):                      # average ranks for ties
        j = i
        while j + 1 < len(allv) and allv[j+1] == allv[i]: j += 1
        ranks[order[i:j+1]] = (i + j)/2 + 1; i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg)))


def r5_rows(r, cond):
    folder = OUT/cond; tb = read(folder/'teacher_boxes.json')
    gts = r.gt_by_image(cond); th = r.base_settings['pseudo_label_confidence']
    rows, gt_rows = [], []
    for i in r.ids:
        m = np.load(folder/'maps'/f'{i}.npz'); t, clipped = m['t'].astype(np.float32), m['clipped']
        h, w = t.shape
        def region(b):
            x0, y0 = int(max(0, np.floor(b[0]))), int(max(0, np.floor(b[1])))
            x1, y1 = int(min(w, max(x0+1, np.ceil(b[2])))), int(min(h, max(y0+1, np.ceil(b[3]))))
            return t[y0:y1, x0:x1], clipped[y0:y1, x0:x1]
        views = {}
        for v in ('raw', 'channel'):
            d = tb[v][str(i)]; keep = [k for k, s in enumerate(d['scores']) if s > th]
            views[v] = ([d['boxes'][k] for k in keep], [d['classes'][k] for k in keep], [d['scores'][k] for k in keep])
        raw_any = tb['raw'][str(i)]
        raw_half = [(b, c) for b, c, s in zip(raw_any['boxes'], raw_any['classes'], raw_any['scores']) if s >= .5]
        pb, pc, ps = views['channel']
        correct = _match(pb, pc, ps, gts[i], r.native)
        for b, c, s, ok in zip(pb, pc, ps, correct):
            if ok < 0: continue
            tr, cr = region(b)
            same = np.array([q for q, cc in raw_half if cc == c]).reshape(-1, 4)
            best = float(iou_matrix(np.array([b]), same).max()) if len(same) else 0.
            rows.append(dict(condition=cond, image_id=i, cls=c, score=s, correct=int(ok), t_box=float(np.median(tr)),
                             clipped_fraction=float(cr.mean()), disagreement=1 - best))
        # GT-side recall by in-box transmission: raw vs restored pseudo-labels (evaluator only)
        for v in ('raw', 'channel'):
            vb, vc, vs = views[v]
            hit = np.zeros(len(gts[i]), bool)
            for gi, g in enumerate(gts[i]):
                if g['iscrowd']: continue
                gb = np.array([[g['bbox'][0], g['bbox'][1], g['bbox'][0]+g['bbox'][2], g['bbox'][1]+g['bbox'][3]]])
                cand = np.array([b for b, c in zip(vb, vc) if c == r.native[g['category_id']]]).reshape(-1, 4)
                hit[gi] = len(cand) > 0 and iou_matrix(cand, gb).max() >= .5
            for gi, g in enumerate(gts[i]):
                if g['iscrowd']: continue
                bb = [g['bbox'][0], g['bbox'][1], g['bbox'][0]+g['bbox'][2], g['bbox'][1]+g['bbox'][3]]
                gt_rows.append(dict(condition=cond, view=v, image_id=i, t_box=float(np.median(region(bb)[0])), found=bool(hit[gi])))
    return rows, gt_rows


def report(resamples=500):
    r = Runner(); out = {}
    rng = np.random.default_rng(2026)
    # ---------- R4 ----------
    r4 = dict(table={}, bootstrap=[], ratios={})
    for cond in CONDITIONS:
        folder = OUT/cond; gtp = GT_DIR/f'{cond}_dev63.json'; gt = read(gtp)
        gtb = r.gt_by_image(cond)
        for v in VIEWS + (('channel_true_ratio',) if (folder/'predictions_channel_true_ratio.json').exists() else ()):
            d = read(folder/f'predictions_{v}.json')
            m = r.metrics(gtp, d)
            r4['table'].setdefault(cond, {})[v] = dict(AP50=100*m['mAP50'], AP=100*m['mAP'])
        for v in ('raw', 'channel'):
            tb = read(folder/'teacher_boxes.json')[v]
            native = {}
            for i in r.ids:
                d = tb[str(i)]; th = r.base_settings['pseudo_label_confidence']
                keep = [k for k, s in enumerate(d['scores']) if s > th]
                native[i] = dict(boxes=np.array([d['boxes'][k] for k in keep]).reshape(-1, 4),
                                 classes=np.array([d['classes'][k] for k in keep], int), scores=np.array([d['scores'][k] for k in keep]))
            q = [x for x in pseudo_quality(r, native, gtb) if x['threshold'] == .7][0]
            r4['table'][cond][v].update(precision_at_0_7=q['precision_at_iou50'], recall_at_0_7=q['object_recall_at_iou50'])
        extra = [('channel_true_ratio', 'channel'), ('channel_true_ratio', 'shared')] if (folder/'predictions_channel_true_ratio.json').exists() else []
        for a, b in COMPARISONS + extra:
            res = fb.paired(gt, read(folder/f'predictions_{a}.json'), read(folder/f'predictions_{b}.json'), resamples, rng)
            r4['bootstrap'].append(dict(condition=cond, comparison=f'{a} - {b}', **res))
            print(f'R4 {cond:8s} {a:8s} - {b:8s} {res["point"]:+6.2f} [{res["ci95"][0]:+6.2f}, {res["ci95"][1]:+6.2f}]', flush=True)
        est = read(folder/'per_image_estimates.json')
        rr = np.array([e['ratios_rgb'] for e in est if e['fallback'] is None])
        r4['ratios'][cond] = dict(images=len(est), fallbacks=sum(e['fallback'] is not None for e in est),
                                  mean_ratio_rgb=rr.mean(axis=0).tolist() if len(rr) else None,
                                  fraction_blue_gt_red=float(np.mean(rr[:, 2] > rr[:, 0])) if len(rr) else None,
                                  fraction_at_bounds=float(np.mean((rr <= .7001) | (rr >= 1.2999))) if len(rr) else None,
                                  true_ratio_rgb=true_ratios().tolist(),
                                  mean_abs_error_vs_true=float(np.abs(rr - true_ratios()).mean()) if len(rr) else None,
                                  fraction_same_order_as_true=float(np.mean([list(np.argsort(x)) == list(np.argsort(true_ratios())) for x in rr])) if len(rr) else None)
    out['R4'] = r4
    # ---------- R5 ----------
    rows, gt_rows = [], []
    for cond in ('moderate', 'severe'):
        a, b = r5_rows(r, cond); rows += a; gt_rows += b
    inc = np.array([1 - x['correct'] for x in rows], bool)
    signals = {'low_transmission': -np.array([x['t_box'] for x in rows]),
               'clipped_fraction': np.array([x['clipped_fraction'] for x in rows]),
               'raw_restored_disagreement': np.array([x['disagreement'] for x in rows])}
    r5 = dict(pseudo_labels=len(rows), incorrect=int(inc.sum()), precision=float(1 - inc.mean()), signals={})
    for name, sc in signals.items():
        cut = np.quantile(sc, 2/3); risky = sc > cut if np.any(sc > cut) else sc >= cut
        r5['signals'][name] = dict(auroc_incorrect=auroc(sc, inc),
                                   gate_removes_fraction_of_incorrect=float(risky[inc].mean()) if inc.any() else float('nan'),
                                   gate_removes_fraction_of_correct=float(risky[~inc].mean()),
                                   precision_kept=float(1 - inc[~risky].mean()), precision_removed=float(1 - inc[risky].mean()) if risky.any() else None)
    tq = np.quantile([x['t_box'] for x in rows], [1/3, 2/3])
    bins = lambda t: 0 if t <= tq[0] else (1 if t <= tq[1] else 2)
    r5['precision_by_t_tertile'] = [float(1 - np.mean([1 - x['correct'] for x in rows if bins(x['t_box']) == k])) for k in range(3)]
    gq = np.quantile([x['t_box'] for x in gt_rows], [1/3, 2/3])
    gbin = lambda t: 0 if t <= gq[0] else (1 if t <= gq[1] else 2)
    r5['gt_recall_by_t_tertile'] = {v: [float(np.mean([x['found'] for x in gt_rows if x['view'] == v and gbin(x['t_box']) == k]))
                                         for k in range(3)] for v in ('raw', 'channel')}
    r5['t_tertile_edges_pseudo'], r5['t_tertile_edges_gt'] = tq.tolist(), gq.tolist()
    passing = [n for n, s in r5['signals'].items() if s['auroc_incorrect'] >= .60 and
               s['gate_removes_fraction_of_incorrect'] > s['gate_removes_fraction_of_correct']]
    r5['go_no_go'] = dict(rule=read(ROOT/'configs/rtt_v2_protocol.json')['r5_go_no_go']['rule'], passing_signals=passing,
                          run_R7=bool(passing), chosen_signal=(max(passing, key=lambda n: r5['signals'][n]['auroc_incorrect']) if passing else None))
    out['R5'] = r5
    save(OUT/'r5_rows.json', rows); save(OUT/'r5_gt_rows.json', gt_rows)
    save(OUT/'summary.json', out)
    print(json.dumps(r5, indent=1))
    return out


if __name__ == '__main__':
    {'run': run, 'true_ratio': run_true_ratio, 'report': report}[sys.argv[1]]()
