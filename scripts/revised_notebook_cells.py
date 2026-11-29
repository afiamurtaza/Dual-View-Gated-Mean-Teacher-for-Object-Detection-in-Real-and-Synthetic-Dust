"""Cell definitions for notebooks Step 2 (frozen diagnostics), Step 3 (main development experiment) and
Step 4 (final held-out experiments). The "Reading the results" cells come from
scripts/revised_notebook_interpretations.json, written after the results were inspected.
These notebooks only read saved results in outputs/; they never start a run."""
import json
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
INTERP_FILE = ROOT/'scripts/revised_notebook_interpretations.json'
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell


def interp(key, default='*Interpretation pending: results not yet inspected.*'):
    data = json.loads(INTERP_FILE.read_text(encoding='utf-8')) if INTERP_FILE.exists() else {}
    return md(data.get(key, default))


def nb02(SETUP):
    return [
        md('''# Step 2 · Frozen-detector diagnostics (no adaptation)

**Earlier design (restore-to-teach).** These checks were planned in `configs/rtt_v2_protocol.json` before any score was seen.
They use the frozen source detector only, so no learning happens here.

**Question A: which image view helps the frozen detector?** We score the detector on six views of each dusty image:
raw, per-channel restoration, shared restoration, a simple enhancement (gray world + CLAHE), extra dust ("Level 0") and a
random tint. One extra check, the **true-ratio check**, restores with the dust generator's *true* colour ratios (our estimated
dust map and colour otherwise). It is not a method, because a real system cannot know the true ratios. It tells us whether
"per-channel does not help" means the idea is wrong or our ratio estimate is wrong.

**Question B: can we spot wrong pseudo-labels?** For pseudo-labels from the restored teacher (score > 0.7), we test whether
an image-only signal tells correct from wrong ones: the estimated transmission inside the box, the share of clipped pixels
after restoration, and disagreement with the raw teacher. A rule fixed in advance decides whether a "reliability gate"
experiment is worth running.

**Data:** the 63 COCO dev images used in Step 3, with mild, moderate and severe synthetic dust. Labels are used only for scoring.
**Code:** `scripts/r4_r5_diagnostics.py`. **Saved results:** `outputs/r4_r5_diagnostics_v1/`.'''),
        code(SETUP),
        md('''## 1. Load the saved results

The diagnostics were run once with `python scripts/r4_r5_diagnostics.py run`, then `true_ratio`, then `report`.
That saved every prediction and a summary with the scores, the confidence intervals (500 paired resamples of the images)
and the pseudo-label analysis. This notebook only reads the summary.'''),
        code(r'''S = read(ROOT/'outputs/r4_r5_diagnostics_v1/summary.json')
R4, R5 = S['R4'], S['R5']   # R4 = question A (views), R5 = question B (pseudo-labels): the keys used in the file
print('Views scored:', list(R4['table']['moderate']))'''),
        md('''## 2. Frozen detector on each view

AP50 (main score) and AP50–95 for every view and dust level, in points (0–100). The last table gives the quality of the
frozen teacher's pseudo-labels at 0.7: precision (how many are right) and recall (how many objects are found).'''),
        code(r'''order = ['raw', 'channel', 'shared', 'channel_true_ratio', 'enhance', 'dtl0', 'tint']
conds = ['mild', 'moderate', 'severe']
T = pd.DataFrame({c: {v: R4['table'][c][v]['AP50'] for v in order if v in R4['table'][c]} for c in conds})
T50 = pd.DataFrame({c: {v: R4['table'][c][v]['AP'] for v in order if v in R4['table'][c]} for c in conds})
display(Markdown('**AP50**')); display(T.round(2)); display(Markdown('**AP50–95**')); display(T50.round(2))
PQ = pd.DataFrame([dict(condition=c, view=v, precision=R4['table'][c][v]['precision_at_0_7'], recall=R4['table'][c][v]['recall_at_0_7'])
                   for c in conds for v in ('raw', 'channel')])
display(Markdown('**Pseudo-label quality at 0.7 (frozen teacher)**')); display(PQ.round(3))
fig, ax = plt.subplots(figsize=(7, 4.5))
for v in T.index:
    ax.plot(conds, T.loc[v], marker='o', label=v, lw=2.5 if v in ('channel', 'shared', 'raw') else 1.5,
            ls='--' if v == 'channel_true_ratio' else '-')
ax.set_ylabel('AP50 (frozen detector)'); ax.set_title('Frozen detector on each view'); ax.grid(alpha=.3); ax.legend(fontsize=9)
plt.savefig(FIG/'fig_step2_frozen_views_ap50.png', dpi=150, bbox_inches='tight'); plt.show()'''),
        md('''## 3. Differences between views, with confidence intervals

Each row is "view A − view B" in AP50 points, with a 95% interval from 500 paired resamples of the 63 images.
If the interval does not include 0, the difference is unlikely to be noise.'''),
        code(r'''B = pd.DataFrame(R4['bootstrap'])
B['95% CI'] = B['ci95'].apply(lambda x: f'[{x[0]:+.2f}, {x[1]:+.2f}]')
B['CI excludes 0'] = B['ci95'].apply(lambda x: x[0] > 0 or x[1] < 0)
display(B.pivot(index='comparison', columns='condition', values='point')[conds].round(2))
display(B[['condition', 'comparison', 'point', '95% CI', 'CI excludes 0']].round(2))'''),
        md('''## 4. Estimated vs true colour ratios

The dust generator dims the colours in the ratio R:G:B = 0.85 : 1 : 1.25 (scaled to mean 1: 0.82 : 0.97 : 1.21), so blue is
dimmed most. Our estimator's ratios $r_c$ are limited to [0.7, 1.3]. The histograms compare our estimates (bars) with the
truth (dashed lines). The truth is used here only for this check.'''),
        code(r'''RT = pd.DataFrame(R4['ratios']).T
display(RT)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, c in zip(axes, conds):
    est = read(ROOT/f'outputs/r4_r5_diagnostics_v1/{c}/per_image_estimates.json')
    rr = np.array([e['ratios_rgb'] for e in est if e['fallback'] is None])
    for k, (name, col) in enumerate(zip('RGB', ('tab:red', 'tab:green', 'tab:blue'))):
        ax.hist(rr[:, k], bins=np.linspace(.68, 1.32, 17), alpha=.5, color=col, label=f'estimated r_{name}')
        ax.axvline(R4['ratios'][c]['true_ratio_rgb'][k], color=col, ls='--')
    ax.set_title(f'{c} (dashed = generator truth)'); ax.set_xlabel('relative attenuation ratio')
axes[0].set_ylabel('images'); axes[0].legend(fontsize=8)
plt.savefig(FIG/'fig_step2_channel_ratios.png', dpi=150, bbox_inches='tight'); plt.show()'''),
        interp('r4'),
        md('''## 5. Can image-only signals spot wrong pseudo-labels?

We take the restored teacher's pseudo-labels (score > 0.7) on moderate and severe dust. A pseudo-label is **wrong** if no
true box of the same class overlaps it with IoU ≥ 0.5. For each signal, **AUROC** is the chance that a random wrong
pseudo-label looks riskier than a random correct one (0.5 = no better than a coin flip). A possible gate would drop the riskiest
third by that signal; the table shows what share of wrong and of correct labels it would drop.
The decision rule (fixed in advance): run the gate experiment only if some signal has AUROC ≥ 0.60 and drops more wrong than
correct labels.'''),
        code(r'''print(f"pseudo-labels: {R5['pseudo_labels']}, incorrect: {R5['incorrect']}, precision: {R5['precision']:.3f}")
display(pd.DataFrame(R5['signals']).T.round(3))
print('Restored pseudo-label precision by in-box transmission tertile (low -> high t):', np.round(R5['precision_by_t_tertile'], 3))
GR = pd.DataFrame(R5['gt_recall_by_t_tertile'], index=['lowest t', 'middle t', 'highest t'])
display(Markdown('**Recall of ground-truth objects by in-box transmission tertile (pseudo-labels at 0.7)**')); display(GR.round(3))
rows = pd.DataFrame(read(ROOT/'outputs/r4_r5_diagnostics_v1/r5_rows.json'))
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, (col, lab) in zip(axes, [('t_box', 'in-box estimated transmission'), ('clipped_fraction', 'clipped-pixel fraction'),
                                 ('disagreement', 'raw-restored disagreement')]):
    bins = np.linspace(rows[col].min(), rows[col].max() + 1e-9, 16)
    ax.hist(rows.loc[rows.correct == 1, col], bins=bins, alpha=.6, density=True, label='correct')
    ax.hist(rows.loc[rows.correct == 0, col], bins=bins, alpha=.6, density=True, label='incorrect')
    ax.set_xlabel(lab)
axes[0].legend(); axes[0].set_ylabel('density')
plt.savefig(FIG/'fig_step2_pseudolabel_signals.png', dpi=150, bbox_inches='tight'); plt.show()
G = R5['go_no_go']
verdict = ('run the gate experiment with ' + G['chosen_signal']) if G['run_R7'] else 'do NOT run the gate experiment'
display(Markdown(f"**Rule fixed in advance:** {G['rule']}\n\n**Result:** signals passing = {G['passing_signals'] or 'none'} → **{verdict}**."))'''),
        interp('r5'),
    ]


def nb03(SETUP):
    return [
        md('''# Step 3 · Main development experiment (earlier design: restore-to-teach)

**Plan:** `configs/rtt_v2_protocol.json`, fixed before the first run (Step 1 checks this).

**Design.** 6 adaptive methods × 4 dust levels (clean, mild, moderate, severe) × 3 seeds = 72 separate online runs, each
starting from the same COCO-trained detector, plus 3 frozen baselines. Every run adapts on the same stream of 63 COCO dev
images. Each image is scored **before** the model learns from it. Afterwards, the final student is scored on 32 other clean
images, to measure forgetting ("retention").

**Method names:**

| Code name | Report name | Teacher sees | Student also sees |
|---|---|---|---|
| `frozen_raw` | Frozen | – (no adaptation) | – |
| `frozen_frontend_channel` / `_shared` | Front end | – (frozen detector on the restored image) | – |
| `generic_ts` | Generic MT | raw image | – |
| `rtt_enhance` | RT-Enhance | simple enhancement | – |
| `rtt_shared` | RT-Shared | shared restoration | – |
| `rtt_channel` | **RT-Channel** | per-channel restoration | – |
| `rtt_channel_dtl0` | RT-Channel + dust | per-channel restoration | extra dust |
| `rtt_channel_tint` | RT-Channel + tint | per-channel restoration | random tint |

**Questions and main comparisons (fixed in advance):**

| Question | Comparison |
|---|---|
| Q1: does a restored teacher help? | rtt_channel − generic_ts |
| Q1: physics restoration or any enhancement? | rtt_channel − rtt_enhance |
| Q2: does per-channel restoration matter? | rtt_channel − rtt_shared |
| Q3: does extra dust on the student help? | rtt_channel_dtl0 − rtt_channel |
| Q3: is it the dust colour, or any tint? | rtt_channel_dtl0 − rtt_channel_tint |
| Q5 (secondary): does adaptation add to the front end? | rtt_channel on restored input − frozen front end |

**Rule for "supported" (fixed in advance):** the seed-mean gain is positive in moderate **and** severe dust, and for **every**
seed the 95% confidence interval excludes 0 in at least one of them. Clean and mild are checks for harm.

**Code:** `scripts/rtt_v2.py`, `scripts/rtt_v2_experiment.py`, `scripts/fast_bootstrap.py`. **Saved results:** `outputs/rtt_v2/`.'''),
        code(SETUP),
        md('''## 1. The saved runs and integrity checks

The runs were made with `python scripts/rtt_v2_experiment.py run`, split over several parallel workers (logs:
`outputs/rtt_v2/run_log*.txt`). This cell does not run anything. It checks that the plan file still has the fingerprint
saved at the first run, counts the saved runs, and shows the workers' own check that the 1,902 dataset files were unchanged.'''),
        code(r'''OUT = ROOT/'outputs/rtt_v2'
integ = read(OUT/'integrity_before.json')
assert integ['config_sha256'] == sha(ROOT/'configs/rtt_v2_protocol.json'), 'The plan file changed after the runs started'
print('Plan fingerprint matches the one saved at the first run.')
logs = sorted(OUT.glob('run_log*.txt'))
n = sum(f.read_text(encoding='utf-8').count('RESULT ') for f in logs)
print(n, 'finished runs logged across', len(logs), 'run logs (72 adaptive + 12 frozen + 1 source = 85)')
assert n == 85
print(sorted({l.strip() for f in logs for l in f.read_text(encoding='utf-8').splitlines() if 'unchanged' in l}))'''),
        md('''## 2. Load the summary

`python scripts/rtt_v2_experiment.py report` made `outputs/rtt_v2/summary.json`. It first checked that our fast scoring code
gives the same AP50 as the official COCO evaluator (the difference is printed below), then computed 95% confidence intervals
from 500 paired resamples of the images, for each seed and each planned comparison.'''),
        code(r'''S = read(OUT/'summary.json'); TAB = S['table']
print('fast scoring vs official COCO evaluator, max |diff|:', S['bootstrap_check_max_abs_diff'])'''),
        md('''## 3. Main table: AP50 on the raw dusty image (mean of 3 seeds)

Each number is the online AP50 of the student over the whole stream, scored on the raw image. The front-end rows instead
score the frozen detector on restored images.'''),
        code(r'''conds = ['clean', 'mild', 'moderate', 'severe']
methods = ['frozen_raw', 'frozen_frontend_shared', 'frozen_frontend_channel', 'generic_ts', 'rtt_enhance', 'rtt_shared',
           'rtt_channel', 'rtt_channel_dtl0', 'rtt_channel_tint']
M = pd.DataFrame({c: {m: TAB[c][m]['student'] for m in methods if m in TAB.get(c, {})} for c in conds}).loc[methods]
display(M.round(2))
display(Markdown('Frozen front-end rows score the frozen detector on restored images; all other rows score the student on the raw image.'))
PS = pd.DataFrame({(c, m): pd.Series(TAB[c][m]['per_seed_student'], index=TAB[c][m]['seeds'])
                   for c in conds for m in methods if m in TAB.get(c, {}) and 'per_seed_student' in TAB[c][m]}).T
display(Markdown('**Per seed**')); display(PS.round(2))'''),
        md('''## 4. More measurements (mean of 3 seeds)

Teacher AP50, AP50 on the teacher's view, the student scored on restored images, the number and quality of pseudo-labels at
0.7, the retention change, run time and GPU memory.'''),
        code(r'''rows = []
for c in conds:
    for m in methods:
        r = TAB.get(c, {}).get(m)
        if r and 'teacher' in r:
            rows.append(dict(condition=c, method=m, student_AP50=r['student'], student_AP50_95=r['student_ap'], teacher_AP50=r['teacher'],
                             teacher_view_AP50=r['teacher_view'], student_on_restored=r['student_restored'], pseudo_labels=r['pseudo_labels'],
                             precision_0_7=r['precision_at_0_7'], recall_0_7=r['recall_at_0_7'], retention_delta=r['retention_delta'],
                             seconds=r['seconds'], peak_gpu_MiB=r['peak_gpu_mib']))
SEC = pd.DataFrame(rows); display(SEC.round(3))'''),
        md('''## 5. Planned comparisons and decisions

First table: each comparison per seed, as "difference [95% interval]". Second table: the seed means and whether the rule
for "supported" is met. The plot shows the same intervals (one dot per seed).'''),
        code(r'''BS = pd.DataFrame(S['bootstrap'])
BS['cell'] = BS.apply(lambda r: f"{r.point:+.2f} [{r.ci95[0]:+.2f}, {r.ci95[1]:+.2f}]", axis=1)
display(BS.pivot_table(index=['label', 'comparison'], columns=['condition', 'seed'], values='cell', aggfunc='first'))
DEC = pd.DataFrame([dict(kind='primary' if d['primary'] else 'secondary', question=d['label'], comparison=d['comparison'],
                         moderate=d['seed_mean']['moderate'], severe=d['seed_mean']['severe'],
                         CI_rule_per_seed=d['ci_excludes_0_for_seed'], supported=d['supported']) for d in S['decisions']])
display(DEC.round(2))
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
labels = [d['comparison'] for d in S['decisions']]
for ax, cond in zip(axes, ('moderate', 'severe')):
    for k, comp in enumerate(labels):
        sub = BS[(BS.comparison == comp) & (BS.condition == cond)]
        for j, (_, r) in enumerate(sub.iterrows()):
            y = k + (j - 1)*0.22
            ax.errorbar(r.point, y, xerr=[[r.point - r.ci95[0]], [r.ci95[1] - r.point]], fmt='o', ms=4, capsize=2,
                        color=['tab:blue', 'tab:orange', 'tab:green'][j], label=f'seed {r.seed}' if k == 0 else None)
    ax.axvline(0, color='k', lw=.8); ax.set_title(cond); ax.set_xlabel('AP50 difference (points), 95% paired CI'); ax.grid(alpha=.3)
axes[0].set_yticks(range(len(labels))); axes[0].set_yticklabels(labels, fontsize=8); axes[0].legend(fontsize=8)
plt.savefig(FIG/'fig_step3_comparisons.png', dpi=150, bbox_inches='tight'); plt.show()'''),
        md('''## 6. AP50 vs dust level

Seed mean per method; the shaded band is the range over the 3 seeds. Dotted lines are frozen baselines.'''),
        code(r'''fig, ax = plt.subplots(figsize=(8, 5))
for m in methods:
    ys = [TAB[c][m]['student'] for c in conds if m in TAB.get(c, {})]
    if len(ys) != len(conds): continue
    lo = [min(TAB[c][m].get('per_seed_student', [TAB[c][m]['student']])) for c in conds]
    hi = [max(TAB[c][m].get('per_seed_student', [TAB[c][m]['student']])) for c in conds]
    ls = ':' if m.startswith('frozen') else '-'
    ax.plot(conds, ys, ls, marker='o', label=m); ax.fill_between(conds, lo, hi, alpha=.12)
ax.set_ylabel('online AP50 (seed mean; band = seed range)'); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title('Detection vs synthetic dust level (development)')
plt.savefig(FIG/'fig_step3_ap50_vs_dust_level.png', dpi=150, bbox_inches='tight'); plt.show()'''),
        md('''## 7. Forgetting on clean images (retention)

After each run, the final student is scored on 32 separate clean images. The table shows the change from the original
detector (67.88 AP50 on these images), with a 95% interval. `guard_0_5_pass` says whether the loss is under 0.5 points,
a limit we had set earlier.'''),
        code(r'''RET = pd.DataFrame(S['retention'])
RET['95% CI'] = RET['ci95'].apply(lambda x: f'[{x[0]:+.2f}, {x[1]:+.2f}]')
RET['CI below 0'] = RET['ci95'].apply(lambda x: x[1] < 0)
display(RET.pivot_table(index='method', columns='condition', values='point', aggfunc='mean')[conds].round(2))
display(Markdown('Mean over seeds above; per run below.'))
display(RET[['method', 'condition', 'seed', 'point', '95% CI', 'CI below 0', 'guard_0_5_pass']].round(2))'''),
        md('''## 8. Pseudo-label recall vs student AP50

Each point is one method at one dust level. Methods whose teacher finds more objects (higher recall) end up with a better student.'''),
        code(r'''fig, ax = plt.subplots(figsize=(7, 4.5))
for c, mk in zip(conds, 'osD^'):
    d = SEC[SEC.condition == c]
    ax.scatter(d.recall_0_7, d.student_AP50, marker=mk, label=c)
    for _, r in d.iterrows(): ax.annotate(r.method.replace('rtt_', ''), (r.recall_0_7, r.student_AP50), fontsize=6)
ax.set_xlabel('pseudo-label object recall at 0.7'); ax.set_ylabel('online student AP50'); ax.legend(); ax.grid(alpha=.3)
plt.savefig(FIG/'fig_step3_recall_vs_ap50.png', dpi=150, bbox_inches='tight'); plt.show()'''),
        interp('r6'),
    ]


def nb04(SETUP):
    return [
        md('''# Step 4 · Final held-out experiments (earlier design: restore-to-teach)

**What is tested.** After Step 3, the methods and settings were frozen in `configs/final_freeze_v1.json`, before any held-out
image was used (its fingerprint is checked below). This step runs the frozen methods on images never used for tuning:
the 92 COCO eval images with synthetic dust, and the real XWOD dust images. The code is the Step 3 code, unchanged.

| Tier | Stream | Methods |
|---|---|---|
| 1 | COCO eval moderate and severe (92 images each); XWOD sand/dust (265 real images) | 4 adaptive × 3 seeds + 4 frozen |
| 2 | COCO eval mild and clean (checks for harm) | 4 adaptive × 3 seeds + 4 frozen |
| 3 | XWOD haze/fog (121 real images; outside our scope) | Generic MT, RT-Channel + 4 frozen |
| 4 | clear → dust → clear (COCO) | Generic MT, RT-Channel + 2 frozen |

The method names are as in Step 3 (RT-Channel = `rtt_channel`, Generic MT = `generic_ts`, Frozen = `frozen_raw`,
Front end = frozen detector on restored images).

**Rules for "supported" (frozen in advance):** COCO: the seed-mean gain is positive in moderate **and** severe, and for every
seed the 95% interval excludes 0 in at least one of them. XWOD: the seed-mean gain is positive and every seed's interval
excludes 0. Retention is measured on 47 separate clean COCO images.

**Code:** `scripts/final_freeze.py`, `scripts/final_experiment.py`. **Saved results:** `outputs/final_v1/`.'''),
        code(SETUP),
        md('''## 1. The freeze and integrity checks

The freeze file must have the same fingerprint as the one saved in the results, and the run logs must report that the
1,902 dataset files were unchanged. Nothing is run here.'''),
        code(r'''OUT = ROOT/'outputs/final_v1'
S = read(OUT/'summary.json')
print('freeze SHA-256 now      :', sha(ROOT/'configs/final_freeze_v1.json'))
print('freeze SHA-256 in report:', S['freeze_sha256'])
assert S['freeze_sha256'] == sha(ROOT/'configs/final_freeze_v1.json')
logs = sorted(OUT.glob('run_log*.txt'))
print(sum(f.read_text(encoding='utf-8').count('RESULT ') for f in logs), 'finished runs logged across', len(logs), 'worker logs')
print([l for f in logs for l in f.read_text(encoding='utf-8').splitlines() if 'unchanged' in l])
print('fast scoring vs official COCO evaluator, max |diff|:', S['bootstrap_check_max_abs_diff'])
TAB = S['table']'''),
        md('''## 2. Main table: AP50 on the raw image (mean of 3 seeds)

Online AP50 of the student over each stream, scored on the raw image; front-end rows score the frozen detector on restored images.'''),
        code(r'''NAMES = {'frozen_raw': 'Frozen', 'frozen_frontend_channel': 'Front end (channel)', 'frozen_frontend_shared': 'Front end (shared)',
         'frozen_frontend_enhance': 'Front end (enhance)', 'generic_ts': 'Generic MT', 'rtt_enhance': 'RT-Enhance',
         'rtt_shared': 'RT-Shared', 'rtt_channel': 'RT-Channel'}
exps = ['eval_clean', 'eval_mild', 'eval_moderate', 'eval_severe', 'xwod_sand_dust', 'xwod_haze_fog', 'cdc_moderate']
M = pd.DataFrame({e: {NAMES[m]: TAB[e][m]['student'] for m in NAMES if m in TAB.get(e, {})} for e in exps}).loc[list(NAMES.values())]
display(M.round(2))
display(Markdown('Front-end rows score the frozen detector on restored images; all other rows score the student on the raw image. '
                 '`cdc_moderate` is the whole clear-dust-clear stream.'))
PS = pd.DataFrame({(e, NAMES[m]): pd.Series(TAB[e][m]['per_seed_student'], index=TAB[e][m]['seeds'])
                   for e in exps for m in NAMES if 'per_seed_student' in TAB.get(e, {}).get(m, {})}).T
display(Markdown('**Per seed**')); display(PS.round(2))'''),
        md('''## 3. More measurements (mean of 3 seeds)

Teacher AP50, AP50 on the teacher's view, the student scored on restored images, pseudo-label count and quality at 0.7,
retention change and time per image.'''),
        code(r'''rows = []
for e in exps:
    for m in NAMES:
        r = TAB.get(e, {}).get(m)
        if r and 'teacher' in r:
            rows.append(dict(experiment=e, method=NAMES[m], student_AP50=r['student'], teacher_AP50=r['teacher'],
                             teacher_view_AP50=r.get('teacher_view'), student_on_restored=r.get('student_restored'),
                             pseudo_labels=r['pseudo_labels'], precision_0_7=r['precision_at_0_7'], recall_0_7=r['recall_at_0_7'],
                             retention_delta=r.get('retention_delta'), sec_per_image=r['seconds_per_image']))
SEC = pd.DataFrame(rows); display(SEC.round(3))'''),
        md('''## 4. Planned comparisons and decisions

Each comparison per stream and seed, as "difference [95% interval]", then the seed means and whether each rule is met. The
plot shows the intervals for the three main streams.'''),
        code(r'''BS = pd.DataFrame(S['bootstrap'])
BS['cell'] = BS.apply(lambda r: f"{r.point:+.2f} [{r.ci95[0]:+.2f}, {r.ci95[1]:+.2f}]", axis=1)
display(BS.pivot_table(index=['comparison'], columns=['experiment', 'seed'], values='cell', aggfunc='first'))
DEC = pd.DataFrame([dict(kind='confirmatory' if d['confirmatory'] else 'secondary', question=d['label'], comparison=d['comparison'],
                         coco_moderate=d['coco_eval']['seed_mean']['eval_moderate'], coco_severe=d['coco_eval']['seed_mean']['eval_severe'],
                         coco_supported=d['coco_eval']['supported'], xwod=d['xwod_sand_dust']['seed_mean'],
                         xwod_supported=d['xwod_sand_dust']['supported']) for d in S['decisions']])
display(DEC.round(2))'''),
        code(r'''main = ['eval_moderate', 'eval_severe', 'xwod_sand_dust']
comps = [d['comparison'] for d in S['decisions']]
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
for ax, e in zip(axes, main):
    for k, comp in enumerate(comps):
        sub = BS[(BS.comparison == comp) & (BS.experiment == e)]
        for j, (_, r) in enumerate(sub.iterrows()):
            y = k + (j - 1)*0.22 if len(sub) > 1 else k
            ax.errorbar(r.point, y, xerr=[[r.point - r.ci95[0]], [r.ci95[1] - r.point]], fmt='o', ms=4, capsize=2,
                        color=['tab:blue', 'tab:orange', 'tab:green'][j % 3])
    ax.axvline(0, color='k', lw=.8); ax.set_title(e); ax.set_xlabel('AP50 difference (points), 95% paired CI'); ax.grid(alpha=.3)
axes[0].set_yticks(range(len(comps))); axes[0].set_yticklabels(comps, fontsize=8)
plt.savefig(FIG/'fig_step4_comparisons.png', dpi=150, bbox_inches='tight'); plt.show()'''),
        md('''## 5. Synthetic dust levels vs real dust

Left: AP50 against the synthetic dust level. Right: AP50 on the real XWOD dust (the black line is Frozen). The last table
gives the estimator's statistics per stream; its mean transmission places real XWOD dust close to synthetic *mild* dust.'''),
        code(r'''conds = ['eval_clean', 'eval_mild', 'eval_moderate', 'eval_severe']
fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw=dict(width_ratios=[3, 2]))
for m, n in NAMES.items():
    ys = [TAB[c][m]['student'] for c in conds]
    ax.plot([c.replace('eval_', '') for c in conds], ys, ':' if m.startswith('frozen') else '-', marker='o', label=n)
ax.set_ylabel('online AP50 (seed mean)'); ax.grid(alpha=.3); ax.legend(fontsize=8); ax.set_title('Held-out COCO: AP50 vs synthetic dust level')
xs = list(NAMES.values()); vals = [TAB['xwod_sand_dust'][m]['student'] for m in NAMES]
bx.barh(xs, vals, color=['0.6' if m.startswith('frozen') else 'tab:blue' for m in NAMES])
bx.axvline(TAB['xwod_sand_dust']['frozen_raw']['student'], color='k', lw=.8); bx.set_xlim(40, 54)
bx.set_title('Real XWOD sand/dust (265 images)'); bx.set_xlabel('AP50'); bx.invert_yaxis()
plt.savefig(FIG/'fig_step4_dust_level_and_xwod.png', dpi=150, bbox_inches='tight'); plt.show()
RS = pd.DataFrame(S['restoration_stats']).T[['images', 'mean_t', 'mean_ratios_rgb', 'blue_above_red', 'at_bounds', 'fallback_rate']]
display(Markdown('**Estimator statistics per stream**')); display(RS)'''),
        md('''## 6. Forgetting on clean images (47 separate clean COCO images)

Change in AP50 of the final student against the original detector, with 95% intervals; `guard_0_5_pass` = loss under 0.5 points.'''),
        code(r'''RET = pd.DataFrame(S['retention']); RET['method'] = RET.method.map(NAMES)
display(RET.pivot_table(index='method', columns='experiment', values='point', aggfunc='mean').round(2))
RET['95% CI'] = RET['ci95'].apply(lambda x: f'[{x[0]:+.2f}, {x[1]:+.2f}]')
display(RET[['method', 'experiment', 'seed', 'point', '95% CI', 'guard_0_5_pass']].round(2))'''),
        md('''## 7. Clear → dust → clear (tier 4)

AP50 in each phase of one long stream: 24 clear images, then the 92 moderate-dust images, then 23 other clear images.
It shows whether a method recovers on clear images after adapting to dust.'''),
        code(r'''C = S['clear_dust_clear']
CDC = pd.DataFrame({NAMES[m]: {ph: np.mean(v) for ph, v in d.items()} for m, d in C.items()})
display(CDC.T.round(2))
CDC.plot(marker='o', figsize=(6, 4)); plt.ylabel('AP50 (seed mean)'); plt.grid(alpha=.3); plt.title('Phases: clear, dust, clear')
plt.savefig(FIG/'fig_step4_clear_dust_clear.png', dpi=150, bbox_inches='tight'); plt.show()'''),
        md('''## 8. Pseudo-label recall vs student AP50

Each point is one method on one stream.'''),
        code(r'''fig, ax = plt.subplots(figsize=(7, 4.5))
for e, mk in zip(['eval_mild', 'eval_moderate', 'eval_severe', 'xwod_sand_dust'], 'osD^'):
    d = SEC[SEC.experiment == e]; ax.scatter(d.recall_0_7, d.student_AP50, marker=mk, label=e)
    for _, r in d.iterrows(): ax.annotate(r.method, (r.recall_0_7, r.student_AP50), fontsize=6)
ax.set_xlabel('pseudo-label object recall at 0.7'); ax.set_ylabel('online student AP50'); ax.legend(fontsize=8); ax.grid(alpha=.3)
plt.savefig(FIG/'fig_step4_recall_vs_ap50.png', dpi=150, bbox_inches='tight'); plt.show()'''),
        interp('r11'),
    ]
