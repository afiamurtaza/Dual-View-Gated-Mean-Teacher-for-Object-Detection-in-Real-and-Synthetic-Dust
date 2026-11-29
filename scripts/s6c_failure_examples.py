"""Qualitative examples for the Discussion: where DVG-MT fails on real XWOD dust, and one success.

  fig_failure_examples.png / .pdf  (rows = examples; columns = Frozen, DVG-MT, restored view R(x))

Predictions are the saved ones; nothing is re-run. DVG-MT = the selected setting (union0.6_gate0.45), seed 2026,
fused output, read from the cross-validation run on the image's own fold (both folds selected the same setting,
so this is the held-out prediction for every image). Frozen = outputs/final_v1/frozen_raw.

Matching per image: detections with score >= 0.5, greedy by score, same class and IoU >= 0.5 = correct;
other detections = false positives; unmatched ground-truth boxes = missed. Small = area < 32^2 (COCO).

Rule-based selection (not hand-picked; logged in fig_failure_examples.selection.json):
  (a) small objects missed: the image with the most missed small boxes under DVG-MT;
  (b) gate switched learning off: among images with estimated t > 0.45 and >= 3 boxes, the lowest DVG-MT recall;
  (c) false positives in dense dust: among images with estimated t <= 0.40, the most DVG-MT false positives;
  (d) success: the image where DVG-MT finds the most boxes that Frozen misses.
Each rule skips images already chosen by an earlier rule. Reads Dataset/ and outputs/ only; writes
outputs/report_figures/.
"""
import csv

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from rd_common import FIGURES, FINAL, FOLDS, OUT, ROOT, gt, main_import, preds, read, save
from s1_offline import fuse

main_import()
from rtt_v2 import physics_restore  # noqa: E402

FIG = FIGURES
RUN = OUT/'step2/runs/union0.6_gate0.45'
SEED, SCORE, IOU, SMALL, GATE = 2026, 0.5, 0.5, 32**2, 0.45
SURF, INK = '#fcfcfb', '#0b0b0b'
COL = dict(tp='#2a78d6', fp='#eb6834', miss='#d62728')
plt.rcParams.update({'font.size': 7, 'figure.facecolor': SURF, 'savefig.facecolor': SURF})


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0]+a[2], a[1]+a[3], b[0]+b[2], b[1]+b[3]
    w = max(0., min(ax2, bx2) - max(a[0], b[0])); h = max(0., min(ay2, by2) - max(a[1], b[1]))
    inter = w*h; u = a[2]*a[3] + b[2]*b[3] - inter
    return inter/u if u > 0 else 0.


def match(gts, dets):
    dets = sorted([d for d in dets if d['score'] >= SCORE], key=lambda d: -d['score'])
    used, tp, fp = set(), [], []
    for d in dets:
        best, j = 0., None
        for k, g in enumerate(gts):
            if k in used or g['category_id'] != d['category_id']:
                continue
            o = iou(d['bbox'], g['bbox'])
            if o > best:
                best, j = o, k
        if j is not None and best >= IOU:
            used.add(j); tp.append(d)
        else:
            fp.append(d)
    miss = [g for k, g in enumerate(gts) if k not in used]
    return tp, fp, miss


def by_image(dets):
    out = {}
    for d in dets:
        out.setdefault(d['image_id'], []).append(d)
    return out


def main():
    g = gt(); folds = read(FOLDS)['folds']
    fold_of = {i: f for f, ids in folds.items() for i in ids}
    dvg = []
    for f in folds:
        folder = RUN/f'fold{f}'/f'seed{SEED}'
        dvg += fuse([read(folder/'predictions_student_input.json'), read(folder/'predictions_student_restored.json')])
    D, F = by_image(dvg), by_image(preds('frozen_raw'))
    G = by_image(g['annotations'])
    t = {r['image_id']: r['mean_t'] for r in read(FINAL/'frozen_frontend_channel/xwod_sand_dust/restoration_stats.json')}
    with (FINAL/'xwod_streams/xwod_sand_dust.meta.csv').open(newline='') as fh:
        path = {int(r['image_id']): r['path'] for r in csv.DictReader(fh)}
    names = {c['id']: c['name'] for c in g['categories']}

    stats = {}
    for im in g['images']:
        i = im['id']; gts = G.get(i, [])
        dt, dfp, dm = match(gts, D.get(i, [])); ft, ffp, fm = match(gts, F.get(i, []))
        stats[i] = dict(n=len(gts), small=sum(x['area'] < SMALL for x in gts),
                        miss_small=sum(x['area'] < SMALL for x in dm), recall=len(dt)/len(gts) if gts else 1.,
                        fp=len(dfp), gain=len(dt) - len(ft), t=t[i], fold=fold_of[i])
    chosen = []

    def pick(cands, key):
        cands = [i for i in cands if i not in chosen]
        i = max(cands, key=key); chosen.append(i); return i

    rows = [
        ('(a) Small, distant objects still missed',
         pick(stats, lambda i: (stats[i]['miss_small'], stats[i]['small']))),
        ('(b) Gate kept learning off (est. t > 0.45), yet detection is poor',
         pick([i for i in stats if stats[i]['t'] > GATE and stats[i]['n'] >= 3],
              lambda i: (-stats[i]['recall'], stats[i]['t']))),
        ('(c) False positives in dense dust (est. t <= 0.40)',
         pick([i for i in stats if stats[i]['t'] <= 0.40], lambda i: (stats[i]['fp'], -stats[i]['recall']))),
        ('(d) Success: objects found that the frozen detector misses',
         pick(stats, lambda i: (stats[i]['gain'], -stats[i]['fp']))),
    ]

    from PIL import Image
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.16, 2.05*len(rows)),
                             gridspec_kw=dict(wspace=0.03, hspace=0.32))
    for r, (title, i) in enumerate(rows):
        bgr = cv2.imread(str(ROOT/'Dataset/XWOD/xwod_curated_v1'/path[i]))
        rgb = bgr[..., ::-1]
        l1 = read(ROOT/'configs/physics_adaptation_v1.json')['physics_level1']
        restored = physics_restore(bgr, l1, True)[..., ::-1]
        gts = G.get(i, [])
        panels = [('Frozen', rgb, F.get(i, [])), ('DVG-MT', rgb, D.get(i, [])),
                  (f'Restored view R(x), est. t = {stats[i]["t"]:.2f}', restored, None)]
        for c, (label, img, dets) in enumerate(panels):
            ax = axes[r, c]; ax.imshow(img); ax.set_axis_off()
            if dets is not None:
                tp, fp, miss = match(gts, dets)
                for x, col, ls in [(m, COL['miss'], (0, (2, 1.5))) for m in miss] + \
                                  [(d, COL['fp'], '-') for d in fp] + [(d, COL['tp'], '-') for d in tp]:
                    b = x['bbox']
                    ax.add_patch(Rectangle((b[0], b[1]), b[2], b[3], fill=False, ec=col, lw=0.9, ls=ls))
                label = f'{label}: {len(tp)}/{len(gts)} found, {len(fp)} false'
            ax.set_title(label, fontsize=6.5, color=INK, pad=2)
        pos = axes[r, 0].get_position()
        fig.text(axes[0, 0].get_position().x0, pos.y1 + 0.028, title, fontsize=7.5, color=INK,
                 fontweight='bold', va='bottom')
    handles = [Line2D([], [], color=COL['tp'], lw=1.2, label='correct detection'),
               Line2D([], [], color=COL['fp'], lw=1.2, label='false positive'),
               Line2D([], [], color=COL['miss'], lw=1.2, ls=(0, (2, 1.5)), label='missed object')]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, axes[-1, 0].get_position().y0 - 0.005))
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG/f'fig_failure_examples.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    log = [dict(row=title, image_id=i, xwod_file=path[i], **stats[i]) for title, i in rows]
    save(FIG/'fig_failure_examples.selection.json',
         dict(rule=__doc__.split('Rule-based selection')[1].split('Reads Dataset')[0].strip(),
              dvgmt=f'{RUN.name}, seed {SEED}, fused', score_threshold=SCORE, iou=IOU, rows=log))
    for x in log:
        print(x)


if __name__ == '__main__':
    main()
