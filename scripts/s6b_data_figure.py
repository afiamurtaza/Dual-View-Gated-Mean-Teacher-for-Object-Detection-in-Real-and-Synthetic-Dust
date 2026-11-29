"""Data figure for Section IV: synthetic dust levels on one COCO eval scene vs real XWOD sand/dust.

  fig_data_real_vs_synthetic.png / .pdf
    Row 1: one held-out COCO eval scene, clean / mild / moderate / severe (the benchmark renders).
    Row 2: four real XWOD sand/dust images, at the 90th, 60th, 30th and 10th percentile of the per-image
           mean estimated transmission t.
    Row 3: distribution of mean estimated t on the 265 XWOD images, against the mean of each synthetic
           level and the DVG-MT gate threshold (0.45).

Selection is rule-based, not hand-picked:
  * COCO scene: among eval scenes with >= 3 boxes and a 4:3 landscape frame, the one whose mean estimated t
    at each level is closest (summed absolute deviation) to that level's mean.
  * XWOD images: the image whose mean estimated t is nearest each percentile.
Estimated t comes from the saved front-end restoration stats in outputs/final_v1 (the same estimator the
gate uses). It is a dark-channel statistic, not a measured density: strongly coloured dust can score a
high t. Reads Dataset/ and outputs/final_v1 only; writes outputs/report_figures/.
"""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from rd_common import FIGURES, FINAL, OUT, ROOT, read, save

FIG = FIGURES
COCO = ROOT/'Dataset/COCO/acv-coco6/acv-coco6/data'
XWOD_IMG = ROOT/'Dataset/XWOD/xwod_curated_v1'
LEVELS = ('clean', 'mild', 'moderate', 'severe')
XWOD_Q = (0.9, 0.6, 0.3, 0.1)
GATE = 0.45
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF})


def mean_t(exp):
    return {r['image_id']: r['mean_t'] for r in read(FINAL/f'frozen_frontend_channel/{exp}/restoration_stats.json')}


def crop43(im):
    """Centre-crop to 4:3 so the panels tile evenly."""
    w, h = im.size
    if w/h > 4/3:
        nw = int(round(h*4/3)); x0 = (w - nw)//2; return im.crop((x0, 0, x0 + nw, h))
    nh = int(round(w*3/4)); y0 = (h - nh)//2; return im.crop((0, y0, w, y0 + nh))


def pick_coco(t):
    g = read(FINAL/'evaluator_only/eval_clean.json')
    nbox = {}
    for a in g['annotations']:
        nbox[a['image_id']] = nbox.get(a['image_id'], 0) + 1
    ok = [im['id'] for im in g['images'] if nbox.get(im['id'], 0) >= 3 and im['width']*3 == im['height']*4]
    ref = {lv: float(np.mean(list(t[lv].values()))) for lv in LEVELS}
    best = min(ok, key=lambda i: sum(abs(t[lv][i] - ref[lv]) for lv in LEVELS))
    name = next(im['file_name'] for im in g['images'] if im['id'] == best)
    paths = {'clean': COCO/'raw/coco/val2017'/name}
    paths.update({lv: COCO/f'processed/coco6/synth/eval/{lv}'/name for lv in LEVELS[1:]})
    return best, paths, ref


def pick_xwod(t):
    with (FINAL/'xwod_streams/xwod_sand_dust.meta.csv').open(newline='') as f:
        path = {int(r['image_id']): r['path'] for r in csv.DictReader(f)}
    ids = list(t); vals = np.array([t[i] for i in ids])
    out = []
    for q in XWOD_Q:
        target = np.quantile(vals, q)
        i = min(ids, key=lambda k: abs(t[k] - target))
        out.append(dict(percentile=int(q*100), image_id=i, mean_t=t[i], path=str(XWOD_IMG/path[i])))
    return out, vals


def main():
    t = {lv: mean_t(f'eval_{lv}') for lv in LEVELS}
    tx = mean_t('xwod_sand_dust')
    cid, cpaths, ref = pick_coco(t)
    xsel, xvals = pick_xwod(tx)

    fig = plt.figure(figsize=(7.16, 5.0))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.78], wspace=0.04, hspace=0.30)
    for k, lv in enumerate(LEVELS):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(crop43(Image.open(cpaths[lv]).convert('RGB'))); ax.set_axis_off()
        sub = 'clear' if lv == 'clean' else f'synthetic {lv}'
        ax.set_title(f'(a) COCO, {sub}\nest. t = {t[lv][cid]:.2f}' if k == 0 else
                     f'COCO, {sub}\nest. t = {t[lv][cid]:.2f}', fontsize=7, color=INK, pad=2)
    for k, s in enumerate(xsel):
        ax = fig.add_subplot(gs[1, k])
        ax.imshow(crop43(Image.open(s['path']).convert('RGB'))); ax.set_axis_off()
        head = '(b) ' if k == 0 else ''
        ax.set_title(f'{head}XWOD, {s["percentile"]}th pct.\nest. t = {s["mean_t"]:.2f}', fontsize=7, color=INK, pad=2)

    ax = fig.add_subplot(gs[2, :])
    bins = np.round(np.arange(0.14, 1.0 + 0.01, 0.02), 2)            # 0.14 ... 1.00 (t = 1 is the fallback)
    counts, _, _ = ax.hist(xvals, bins=bins, color='#9a9994', edgecolor=SURF, lw=0.4, zorder=2)
    assert int(counts.sum()) == len(xvals), 'histogram dropped images'
    ymax = counts.max()*1.45
    for k, lv in enumerate(LEVELS):
        ax.axvline(ref[lv], color=CAT[k], lw=1.4, zorder=3)
        ax.text(ref[lv], ymax*0.99, 'clear' if lv == 'clean' else lv, color=CAT[k],
                fontsize=6.5, ha='center', va='top',
                bbox=dict(boxstyle='square,pad=0.15', fc=SURF, ec='none'), zorder=4)
    ax.axvline(GATE, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=3)
    ax.text(GATE, ymax*0.99, 'gate', fontsize=6.5, color=INK, ha='center', va='top',
            bbox=dict(boxstyle='square,pad=0.15', fc=SURF, ec='none'), zorder=4)
    ax.set_ylim(0, ymax); ax.set_xlim(bins[0], bins[-1])
    ax.set_xlabel('mean estimated transmission t per image (lower = denser by the estimate)', fontsize=7, labelpad=1)
    ax.set_ylabel('XWOD images', fontsize=7)
    ax.tick_params(labelsize=6.5, length=2)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_title(f'(c) Per-image mean estimated t on 265 XWOD images (bars, mean {xvals.mean():.2f}) '
                 f'vs synthetic level means', fontsize=7,
                 color=INK, loc='left', pad=2)

    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG/f'fig_data_real_vs_synthetic.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    save(FIG/'fig_data_real_vs_synthetic.selection.json', dict(
        rule=__doc__.split('Selection is rule-based, not hand-picked:')[1].split('Estimated t')[0].strip(),
        coco_eval_image_id=cid, coco_mean_t={lv: t[lv][cid] for lv in LEVELS},
        synthetic_level_mean_t=ref, xwod=xsel,
        xwod_mean_t=dict(mean=float(xvals.mean()), median=float(np.median(xvals)),
                         gated_fraction=float((xvals > GATE).mean()))))
    print('wrote', FIG/'fig_data_real_vs_synthetic.png', '| coco', cid, '| xwod',
          [(s['percentile'], s['image_id'], round(s['mean_t'], 3)) for s in xsel],
          '| level means', {k: round(v, 3) for k, v in ref.items()},
          '| xwod mean', round(float(xvals.mean()), 3), 'gated', round(float((xvals > GATE).mean()), 3))


if __name__ == '__main__':
    main()
