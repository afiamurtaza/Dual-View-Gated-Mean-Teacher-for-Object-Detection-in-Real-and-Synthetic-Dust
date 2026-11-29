"""Report figures for the real-dust study (static PNG, light background, print-friendly).

  fig_realdust_density_tertiles.png   Step 1 motivation: AP50 by estimated-density tertile (why the gate)
  fig_realdust_cv_results.png         Steps 2-3: pooled cross-validated AP50 on 265 XWOD images, with the oracle ceiling
  fig_realdust_controls.png           Step 4: candidate minus matched control, per-seed paired 95% CIs
  fig_realdust_synthetic.png          Step 4: the same candidate on held-out synthetic COCO, AP50 vs dust level
Reads only outputs/dvg_mt and outputs/final_v1 (read-only). Writes outputs/report_figures/.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from rd_common import FIGURES, FINAL, OUT, read

FIG = FIGURES
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']   # validated fixed order
NEUTRAL = '#9a9994'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF})


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG/name, dpi=200, bbox_inches='tight'); plt.close(fig); print('wrote', FIG/name)


def density_tertiles():
    d = read(OUT/'step1/offline_diagnostics.json')['D_tertiles']
    arms = [('frozen_raw', 'Frozen'), ('frozen_frontend_channel', 'Front end (restored)'),
            ('generic_ts', 'Generic MT'), ('rtt_channel', 'RT-Channel')]
    groups = list(d['sizes'])
    fig, ax = plt.subplots(figsize=(6.2, 3.0)); w = 0.2
    for k, (key, label) in enumerate(arms):
        vals = [d['ap50'][key][gname] for gname in groups]
        x = np.arange(len(groups)) + (k - 1.5)*w
        ax.bar(x, vals, w*0.92, color=CAT[k], label=label, zorder=2)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.6, f'{v:.0f}', ha='center', va='bottom', fontsize=7, color=INK2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f'{gname}\n(n={d["sizes"][gname]})' for gname in groups])
    ax.set_ylabel('AP50 (online, 3-seed mean)'); ax.set_ylim(35, 72)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.legend(frameon=False, ncol=4, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, 1.13))
    ax.set_title('Real dust by estimated density: adaptation helps dense images, hurts light ones', fontsize=9, color=INK, pad=22)
    _save(fig, 'fig_realdust_density_tertiles.png')


def cv_results():
    rep = read(OUT/'step2/step2_report.json')['pooled']
    seeds = sorted(rep)
    oracle = np.mean([read(OUT/f'step1/oracle/seed{s}/result.json')['online_student']['mAP50']*100 for s in (2026, 2027)])
    rows = [('Frozen detector', 'frozen', NEUTRAL), ('Generic MT', 'base', NEUTRAL),
            ('Generic MT + test-time fusion', 'base_tta', NEUTRAL),
            ('DVG-MT without fusion', 'selected_raw', CAT[0]), ('DVG-MT', 'selected', CAT[0])]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for i, (label, key, col) in enumerate(rows):
        vals = [rep[s][key] for s in seeds]; m = float(np.mean(vals))
        ax.barh(i, m - 40, left=40, height=0.62, color=col, zorder=2)
        if len(set(np.round(vals, 3))) > 1:
            ax.plot([min(vals), max(vals)], [i, i], color=INK, lw=1.2, zorder=3)
        ax.text(max(vals) + 0.25, i, f'{m:.1f}', va='center', fontsize=8, color=INK)
    ax.axvline(oracle, color=INK2, ls='--', lw=1)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -1.1)
    ax.text(oracle - 0.2, -0.8, f'oracle ceiling {oracle:.1f} (true labels)', ha='right', va='center', fontsize=7, color=INK2)
    ax.set_xlim(40, 59); ax.set_xlabel('AP50, 265 real dust images (each scored by a model tuned on the other fold)')
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_title('Real dust, cross-validated (bar = 3-seed mean, line = seed range)', fontsize=9, color=INK)
    _save(fig, 'fig_realdust_cv_results.png')


def controls():
    rep = read(OUT/'step4/step4_report.json')['controls']
    names = {'ctl_enhance': 'vs enhancement as second view', 'ctl_contrast': 'vs contrast gate (non-physical)',
             'ctl_random': 'vs random gate (same fraction)'}
    marks = ['o', 's', '^']
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    for i, (key, label) in enumerate(names.items()):
        for j, r in enumerate(rep[key]):
            c = r['raw']['sel_minus_ctl']; y = i + (j - 1)*0.2
            ax.errorbar(c['point'], y, xerr=[[c['point'] - c['ci95'][0]], [c['ci95'][1] - c['point']]], fmt=marks[j],
                        ms=5, color=CAT[j], ecolor=CAT[j], elinewidth=1.4, capsize=2,
                        label=f'seed {r["seed"]}' if i == 0 else None, zorder=3)
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(list(names.values())); ax.invert_yaxis()
    ax.set_xlabel('DVG-MT (without fusion) minus control, AP50 points, paired 95% CI')
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.legend(frameon=False, fontsize=7.5, loc='lower right')
    ax.set_title('Matched controls on real dust: the physics parts are not necessary', fontsize=9, color=INK)
    _save(fig, 'fig_realdust_controls.png')


def synthetic():
    rep = read(OUT/'step4/step4_report.json')['synthetic']
    S11 = read(FINAL/'summary.json')['table']
    levels = ['eval_clean', 'eval_mild', 'eval_moderate', 'eval_severe']; xs = np.arange(4)
    series = [('Frozen', [S11[e]['frozen_raw']['student'] for e in levels], NEUTRAL, ':', 'o'),
              ('Front end (restored)', [S11[e]['frozen_frontend_channel']['student'] for e in levels], CAT[1], '--', 's'),
              ('Generic MT', [S11[e]['generic_ts']['student'] for e in levels], CAT[2], '-', 'v'),
              ('RT-Channel', [S11[e]['rtt_channel']['student'] for e in levels], CAT[3], '-', 'D'),
              ('DVG-MT without fusion', [np.mean([r['raw'] for r in rep[e]['runs']]) for e in levels], CAT[0], '-', 'o'),
              ('DVG-MT', [np.mean([r['tta'] for r in rep[e]['runs']]) for e in levels], CAT[0], '--', '^')]
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    for label, ys, col, ls, mk in series:
        ax.plot(xs, ys, ls, color=col, marker=mk, ms=5, lw=2, label=label, zorder=3)
    ends = sorted([(s[1][-1], s[0]) for s in series])
    last = -1e9
    for y, label in ends:                         # direct labels at the right end, nudged apart
        y_t = max(y, last + 2.6); last = y_t
        ax.text(3.14, y_t, label, va='center', fontsize=7, color=INK2)
    gated = [np.mean([r['gated'] for r in rep[e]['runs']]) for e in levels]
    ax.set_xticks(xs); ax.set_xticklabels([f'{e.replace("eval_", "")}\nskipped {g:.0f}/92' for e, g in zip(levels, gated)])
    ax.set_xlim(-0.2, 4.0); ax.set_ylabel('AP50 (online, 3-seed mean)')
    ax.set_xlabel('synthetic dust level (skipped = images the density gate kept out of training)', fontsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.legend(frameon=False, fontsize=7, loc='lower left')
    ax.set_title('Synthetic COCO (no tuning): DVG-MT is best at every level', fontsize=9, color=INK)
    _save(fig, 'fig_realdust_synthetic.png')


if __name__ == '__main__':
    density_tertiles(); cv_results(); controls(); synthetic()
