"""Build and execute the main-model notebook: notebooks/Step5_DVG_MT_Main_Model.ipynb.

The notebook only reads saved result files in outputs/ (no model runs). Text cells come before their code.
Run from scripts/: python build_dvgmt_notebook.py
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

from rd_common import ROOT

NB = ROOT/'notebooks'/'Step5_DVG_MT_Main_Model.ipynb'
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Step 5 · DVG-MT, our main model, and its results

**DVG-MT (Dual-View Gated Mean Teacher)** adapts a COCO-trained Faster R-CNN online to unlabelled dusty images, using a mean teacher that trains only 16 small adapters. It grew out of the earlier design in Steps 1 to 4 (restore-to-teach), which worked on dense synthetic dust but not on real dust. It adds three things to a standard mean teacher:

1. **Dual-view teacher:** pseudo-labels are merged (class-aware NMS, IoU 0.5) from the teacher's detections above 0.6 on the raw image *and* on an image-only physically restored copy.
2. **Density gate:** an image whose mean estimated transmission is above 0.45 (light dust) gives no pseudo-labels.
3. **Test-time fusion:** the output fuses the student's detections on the raw and the restored image (weighted box fusion, IoU 0.55).

This notebook only reads saved results from `outputs/dvg_mt/` (no model is run). That folder's `README.md` lists every experiment, its code and how to re-run it; each `step*/STEP*_FINDINGS.md` file explains one experiment in detail.

**Research questions:** RQ1: does it work on real dust? RQ2: does it also work on synthetic dust, without re-tuning? RQ3: which parts matter? RQ4: what does it cost (forgetting over a long stream)?

| Section | Question |
|---|---|
| 1 | RQ1: real dust, cross-validated (main result) |
| 1b | RQ1: training and accuracy curves |
| 2 | RQ1: real dust, one long stream |
| 3 | RQ2: synthetic dust, no tuning |
| 4 | RQ3: each part alone |
| 5 | RQ3: is the dust physics needed? |
| 6 | RQ4: drift variants (tried, not adopted) |
| 7 | Figures |

**Names:** Frozen = the original detector with no adaptation; Generic MT = a plain mean teacher on the raw image (same engine); RT-Channel = the earlier restore-to-teach design (Steps 1 to 4); "fusion" = the test-time fusion of part 3."""),
    code("""import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

def first(*paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    raise FileNotFoundError(paths)

OUT = first('../outputs/dvg_mt')                        # DVG-MT results
FIG = first('../outputs/report_figures')                 # report figures
FINAL = first('../outputs/final_v1/summary.json')        # earlier design's held-out results (Step 4)
load = lambda p: json.loads(Path(p).read_text())
ci = lambda x: f"{x['point']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]"
SEEDS = ['2026', '2027', '2028']
print('results from', OUT.resolve())"""),
    md("""## 1. RQ1: real dust, cross-validated

The 265 real XWOD sand/dust images are split into two folds (A: 133 images, B: 132), keeping near-identical photos in the same fold. Settings are chosen on one fold and tested on the other, with 3 seeds. The two test folds are then pooled, so every image is scored by a model whose settings were chosen without its labels. The same setting (DVG-MT) won on both folds. The second table gives each gain with its 95% interval per seed."""),
    code("""rep = load(OUT/'step2/step2_report.json')['pooled']
names = {'frozen': 'Frozen', 'base': 'Generic MT', 'base_tta': 'Generic MT + fusion',
         'selected_raw': 'DVG-MT without fusion', 'selected': 'DVG-MT'}
tab = pd.DataFrame({s: {names[k]: rep[s][k] for k in names} for s in sorted(rep)})
tab.insert(0, 'mean', tab.mean(axis=1))
oracle = [load(OUT/f'step1/oracle_seed{s}.json' if (OUT/f'step1/oracle_seed{s}.json').exists()
               else OUT/f'step1/oracle/seed{s}/result.json')['online_student']['mAP50']*100 for s in (2026, 2027)]
tab.loc['Oracle (true labels, reference)'] = [sum(oracle)/2, oracle[0], oracle[1], float('nan')]
tab.round(2)"""),
    code("""keys = [k for k in rep['2026'] if isinstance(rep['2026'][k], dict) and 'ci95' in rep['2026'][k]]
pd.DataFrame({k: {f's{s}': ci(rep[s][k]) for s in sorted(rep)} for k in keys}).T"""),
    md("""**Reading.** DVG-MT reaches 53.9 AP50, +5.4 over the frozen detector and +4.1 over Generic MT; every seed's interval excludes 0 (supported). Without fusion it is still +2.9 over Generic MT (supported), so the gain comes from learning, not only from fusion. An oracle that trains the same engine on the true boxes reaches 56.1 without fusion; DVG-MT without fusion (52.7) therefore recovers about 55% of the gap between Frozen (48.5) and this oracle: (52.72 − 48.52) / (56.13 − 48.52). The oracle has no fusion, so this is the like-for-like comparison."""),
    md("""## 1b. RQ1: training and accuracy curves (the two test streams, 3 seeds)

Every adaptation run logs, for each batch, the loss of each optimiser step, the number of pseudo-labels that reached the student and the number of gated images (`update_log.json`). The first cell shows the raw log of one run. The second cell draws the report figure from these logs and the saved predictions, and saves it to `outputs/report_figures/fig_training_curves.pdf`.

- **Training curve:** the mean loss of each batch, as a moving average over 5 batches (3 seeds averaged). Online adaptation sees new images in every batch, so the loss is not expected to fall as it does over epochs; the curve shows that training stays stable.
- **Accuracy curve:** AP50 on all images seen so far minus the frozen detector's AP50 on the same images (3 seeds averaged). Each image is predicted before any update that uses it, and DVG-MT is scored on its fused output, as in Section 1. Subtracting the frozen detector removes jumps that come from rare classes entering the average (bicycle has only 3 boxes in fold A and 2 in fold B).
- The two cross-validation test streams are drawn one after the other: fold A (133 images), then fold B (132)."""),
    code("""RUNS = OUT/'step2/runs'
log_file = RUNS/'union0.6_gate0.45/foldA/seed2026/update_log.json'
if log_file.exists():
    log = load(log_file)
    batches = pd.DataFrame([dict(batch=b['batch'], images=b['images'], optimizer_steps=b['optimizer_steps'],
                                 mean_loss=round(sum(b['losses'])/len(b['losses']), 3) if b['losses'] else None,
                                 pseudo_labels=b['pseudo_labels'], gated_images=b['gated_images']) for b in log])
    print('DVG-MT, fold A stream, seed 2026: first 10 of', len(batches), 'batches')
    display(batches.head(10))
else:
    print('The per-batch logs are only in the full project folder (outputs/dvg_mt/step2/runs).')"""),
    code(r"""import sys
import numpy as np
import matplotlib.pyplot as plt

METHODS = {'DVG-MT': 'union0.6_gate0.45', 'Generic MT': 'base'}     # run folders in outputs/step2/runs
COLOURS = {'DVG-MT': '#2a78d6', 'Generic MT': '#eb6834'}
SMOOTH = 5      # loss: moving average over 5 batches
START = 20      # accuracy: start once 20 images have been seen (AP on fewer images is too noisy)


def moving_average(y, k=SMOOTH):
    # mean of the last k batches that had an update (a batch with no update has no loss: NaN)
    out = []
    for i in range(len(y)):
        w = y[max(0, i - k + 1):i + 1]
        w = w[~np.isnan(w)]
        out.append(w.mean() if len(w) else np.nan)
    return np.array(out)


def running_ap(gt_all, dets, log):
    # AP50 on all images seen so far, after each batch
    seen, n, ap = [], [], []
    for b in log:
        seen += b['image_ids']
        if len(seen) >= START:
            n.append(len(seen)); ap.append(coco_ap50(gt_all, dets, ids=seen))
    return np.array(n), np.array(ap)


if (RUNS/'base').exists():
    sys.path.insert(0, str(first('../scripts').resolve()))
    from rd_common import coco_ap50, gt, preds
    from s1_offline import fuse
    gt_all, frozen = gt(), preds('frozen_raw')
    curves, rows = {}, {}
    for fold in ['A', 'B']:
        frozen_ap = None
        for method, folder in METHODS.items():
            loss, gain, labels, idle = [], [], [], []
            for seed in SEEDS:
                run = RUNS/folder/f'fold{fold}'/f'seed{seed}'
                log = load(run/'update_log.json')
                dets = load(run/'predictions_student_input.json')
                if method == 'DVG-MT':                                   # scored on its fused output
                    dets = fuse([dets, load(run/'predictions_student_restored.json')])
                if frozen_ap is None:                                    # same image order for every run
                    _, frozen_ap = running_ap(gt_all, frozen, log)
                n, ap = running_ap(gt_all, dets, log)
                batch_loss = np.array([np.mean(b['losses']) if b['losses'] else np.nan for b in log])
                loss.append(moving_average(batch_loss)); gain.append(ap - frozen_ap)
                labels.append(sum(b['pseudo_labels'] for b in log)); idle.append(sum(not b['losses'] for b in log))
            images = np.cumsum([b['images'] for b in log])
            curves[fold, method] = dict(images=images, loss=np.mean(loss, 0), n=n, gain=np.mean(gain, 0))
            rows[f'fold {fold}', method] = {'pseudo-labels': np.mean(labels), 'batches without update': np.mean(idle),
                                            'final gain over Frozen (AP50)': np.mean(gain, 0)[-1]}

    shift = {'A': 0, 'B': curves['A', 'DVG-MT']['images'][-1]}          # fold B is drawn after fold A
    with plt.rc_context({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 3.3), sharex=True)
        for method, colour in COLOURS.items():
            for fold in ['A', 'B']:
                c = curves[fold, method]
                ax1.plot(c['images'] + shift[fold], c['loss'], color=colour, lw=1.4, label=method if fold == 'A' else None)
                ax2.plot(c['n'] + shift[fold], c['gain'], color=colour, lw=1.4)
        ax2.axhline(0, color='0.45', lw=0.9, ls='--')
        ax2.text(3, 0.4, 'Frozen', color='0.45', fontsize=6.5)
        for ax in (ax1, ax2):
            ax.axvline(shift['B'], color='0.6', lw=0.8, ls=':')
            ax.grid(axis='y', color='0.9', lw=0.6)
        ax1.set_ylim(0, 0.45)
        ax1.text(shift['B'] / 2, 0.42, 'fold A stream', ha='center', fontsize=6.5, color='0.3')
        ax1.text(shift['B'] * 1.5, 0.42, 'fold B stream', ha='center', fontsize=6.5, color='0.3')
        ax1.set_ylabel('(a) training loss')
        ax2.set_ylabel('(b) AP$_{50}$ gain\nover Frozen')
        ax2.set_xlabel('images streamed')
        ax1.legend(frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout()
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG/'fig_training_curves.pdf', bbox_inches='tight')
        fig.savefig(FIG/'fig_training_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
    display(pd.DataFrame(rows).T.round(2))
else:
    print('The run logs are only in the full project folder: showing the saved figure.')
    display(Image(filename=str(FIG/'fig_training_curves.png'), width=450))"""),
    md("""**Reading.** Training is stable for both methods. DVG-MT trains on about half as many pseudo-labels as Generic MT and makes no update on 5–6 batches per fold (the gate). On the fold A stream its gain over the frozen detector grows from 0 to about +6 as it adapts, while Generic MT stays near +2. On the fold B stream DVG-MT leads from the start and its gain narrows to about +5; Generic MT ends level with Frozen."""),
    md("## 2. RQ1: real dust, one long stream (all 265 images, same order as the baselines)"),
    code("""fs = load(OUT/'step4/main_vs_baselines.json')['xwod_full_stream']
rows = {}
for ro, label in (('tta', 'DVG-MT'), ('raw', 'DVG-MT without fusion')):
    for k, name in (('vs_rtt_channel', 'RT-Channel'), ('vs_generic', 'Generic MT'), ('vs_frozen', 'Frozen')):
        rows[f'{label} - {name}'] = {f"s{r['seed']}": ci(r[k]) for r in fs[ro]}
ret = load(OUT/'step4/step4_report.json')['retention_full_xwod']
print('DVG-MT retention (clean probe, minus source):', [round(r['retention_delta'], 2) for r in ret['runs']],
      '| earlier-design runs:', {k: round(v, 2) for k, v in ret['r11_retention_means'].items()})
pd.DataFrame(rows).T"""),
    md("""**Reading.** On one long stream the gain over Generic MT shrinks to about +2.6 (1 of 3 seed intervals excludes 0), and retention (the change on clean images) is about −4.3. Slowly drifting away from the original detector is the main weakness. DVG-MT still beats the earlier design (RT-Channel) on every seed."""),
    md("## 3. RQ2: synthetic dust (held-out COCO eval, 92 images per level, settings unchanged from XWOD)"),
    code("""syn = load(OUT/'step4/step4_report.json')['synthetic']
s11 = load(FINAL)['table']
levels = ['eval_clean', 'eval_mild', 'eval_moderate', 'eval_severe']
mean = lambda rows, k: sum(r[k] for r in rows)/len(rows)
t = pd.DataFrame({e.replace('eval_', ''): {
    'Frozen': s11[e]['frozen_raw']['student'], 'Front end': s11[e]['frozen_frontend_channel']['student'],
    'Generic MT': s11[e]['generic_ts']['student'], 'RT-Channel': s11[e]['rtt_channel']['student'],
    'DVG-MT without fusion': mean(syn[e]['runs'], 'raw'), 'DVG-MT': mean(syn[e]['runs'], 'tta'),
    'images gated (of 92)': mean(syn[e]['runs'], 'gated'), 'retention': mean(syn[e]['runs'], 'retention_delta')}
    for e in levels})
t.round(2)"""),
    code("""mb = load(OUT/'step4/main_vs_baselines.json')['synthetic']
rows = {}
for e in levels:
    lv = e.replace('eval_', '')
    rows[f'{lv}: DVG-MT w/o fusion - Generic MT'] = {f"s{r['seed']}": ci(r['vs_generic']) for r in syn[e]['runs']}
    rows[f'{lv}: DVG-MT - RT-Channel'] = {f"s{r['seed']}": ci(r['vs_rtt_channel']) for r in mb[e]}
    rows[f'{lv}: DVG-MT - Front end'] = {f"s{r['seed']}": ci(r['vs_frontend_channel']) for r in mb[e]}
pd.DataFrame(rows).T"""),
    md("""**Reading.** With no tuning on synthetic data, DVG-MT is the best system at every level. The gate switches learning off on clean images (all 92 gated, retention 0) and leaves it on in dense dust (6 of 92 gated in severe). Without fusion it matches RT-Channel in moderate and severe dust and removes RT-Channel's clean and mild harm."""),
    md("## 4. RQ3: each part alone (tuning folds, seed 2026, single runs; AP50 minus Generic MT)"),
    code("""sel = load(OUT/'step2/selection.json')
var = {'thr0.5': 'Lower threshold (0.5) only', 'union0.6': 'Dual view only', 'gate0.45': 'Density gate only',
       'union0.6_gate0.45': 'Dual view + gate (DVG-MT)'}
rows = {}
for v, name in var.items():
    rows[name] = {}
    for f in ('A', 'B'):
        a = sel[f]['tuning_ap50']
        for ro, lab in (('raw', 'w/o fusion'), ('tta', 'with fusion')):
            rows[name][f'fold {f}, {lab}'] = a[f'{v}|{ro}'] - a[f'base|{ro}']
pd.DataFrame(rows).T.round(2)"""),
    md("""**Reading.** Each part alone helps on one fold and hurts on the other. Only the combination helps on both: the dual view supplies more labels, and the gate stops the harm on light images. These are single runs (GPU noise is about 0.7 AP50)."""),
    md("## 5. RQ3: is the dust physics necessary? (matched controls, folds pooled, 3 seeds)"),
    code("""ctl = load(OUT/'step4/step4_report.json')['controls']
label = {'ctl_enhance': 'enhancement view instead of restored view', 'ctl_contrast': 'contrast gate instead of transmission gate',
         'ctl_random': 'random gate, same fraction'}
pd.DataFrame({label[k]: {f"s{r['seed']}": ci(r['raw']['sel_minus_ctl']) for r in v} for k, v in ctl.items()}).T"""),
    md("""**Reading.** DVG-MT minus each control. No control is clearly worse: the gain comes from having a second teacher view and from learning on fewer, more useful images. The physics restoration and the transmission estimate are one working way to get these, not a requirement."""),
    md("## 6. RQ4: drift variants on the long stream (tried, not adopted)"),
    code("""s5 = load(OUT/'step5/step5_report.json')
rows = {}
for name, runs in s5.items():
    row = {'AP50 w/o fusion': sum(r['raw'] for r in runs)/3, 'AP50 with fusion': sum(r['tta'] for r in runs)/3}
    pre = [r.get('retention_pre_reset_mean') for r in runs]
    row['retention'] = (sum(pre)/3 if None not in pre else sum(r['retention'] for r in runs)/3)
    if 'tta_vs_no_reset' in runs[0]:
        row.update({f"with fusion - no reset, s{r['seed']}": ci(r['tta_vs_no_reset']) for r in runs})
    rows[name] = row
pd.DataFrame(rows).T"""),
    md("""**Reading.** No variant gives a measurable AP50 gain (every interval includes 0). Resetting the adapters to the source every 64 images roughly halves the forgetting (retention is scored just before each reset). So the reset is reported as a way to reduce forgetting, not as part of the model."""),
    md("## 7. Figures (saved in `outputs/report_figures/`)"),
    code("""for name in ('fig_realdust_cv_results', 'fig_realdust_synthetic', 'fig_realdust_controls', 'fig_realdust_density_tertiles'):
    print(name); display(Image(filename=str(FIG/f'{name}.png'), width=700))"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'adv_cv_project', 'display_name': 'Python (adv_cv_project)', 'language': 'python'}})
NB.parent.mkdir(exist_ok=True)
NotebookClient(nb, timeout=600, kernel_name='adv_cv_project', resources={'metadata': {'path': str(NB.parent)}}).execute()
NB.write_text(nbf.writes(nb), encoding='utf-8')
errors = [o for c in nb.cells if c.cell_type == 'code' for o in c.get('outputs', []) if o.get('output_type') == 'error']
print('wrote', NB, '| errors:', len(errors))
