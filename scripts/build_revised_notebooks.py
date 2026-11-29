"""Build (and optionally execute) notebooks Step1-Step4 in notebooks/.

Usage: python build_revised_notebooks.py 01 [--execute]      (keys 01, 02, 03, 04)
The experiments themselves are run by scripts in scripts/; these notebooks only read the saved
results in outputs/, show them and explain each step. Every step has a text cell first, then its code.
"""
from pathlib import Path
import sys
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT/'notebooks'
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

SETUP = r'''import sys, json, hashlib
from pathlib import Path
ROOT = Path.cwd().resolve()
while not (ROOT/'configs/rtt_v2_protocol.json').exists():   # the project root holds configs/
    if ROOT == ROOT.parent:
        raise FileNotFoundError('Open this notebook from inside the project folder.')
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT/'scripts'))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
pd.set_option('display.precision', 2)
FIG = ROOT/'outputs/report_figures'; FIG.mkdir(parents=True, exist_ok=True)
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
print('Project root:', ROOT)'''


def nb01():
    cells = [
        md('''# Step 1 · The fixed experiment plan and the method's parts

**Earlier design: restore-to-teach (RT-Channel).** Our final model, DVG-MT, is in Step 5. Steps 1 to 4 cover the earlier
design it grew out of, which the report uses for comparison.

**The idea in one line.** A mean teacher adapts the detector online to unlabelled dusty images. The teacher makes
pseudo-labels from a *physically restored* (de-dusted) copy of each image ("restore to teach"), while the student learns on
the raw dusty image, optionally with a little extra dust added ("degrade to learn").

**What this notebook does.** It runs no adaptation. It shows the experiment plan that was fixed before any results were seen,
explains each part of the method with its equation, runs a few quick correctness checks, and shows what each method sees.

| Section | What it shows |
|---|---|
| 1 | The fixed experiment plan (`configs/rtt_v2_protocol.json`) and proof it did not change after the runs started |
| 2 | Restoration: per-channel vs shared transmission |
| 3 | Teacher views: raw, channel, shared, enhance |
| 4 | Student views: generic, extra dust ("Level 0"), random tint |
| 5 | The learner and what it records |
| 6 | Correctness checks (need the COCO data; skipped otherwise) |
| 7 | What each method sees, on two dev images |

**Method names used in the code:** `generic_ts` = Generic MT (plain mean teacher, no restoration); `rtt_channel` = RT-Channel
(teacher sees the per-channel restoration); `rtt_shared` = RT-Shared (one transmission for all colours); `rtt_enhance` =
RT-Enhance (teacher sees a simple non-physical enhancement); `_dtl0` / `_tint` = the student also sees extra dust / a random tint;
`frozen_raw` = Frozen (no adaptation); `frozen_frontend_*` = the frozen detector run on the restored image ("front end").

Code: `scripts/rtt_v2.py` (the parts), `scripts/rtt_v2_experiment.py` (runs the Step 3 experiment), `scripts/fast_bootstrap.py` (confidence intervals).'''),
        code(SETUP),
        md('''## 1. The fixed experiment plan

The plan (methods, comparisons, seeds and the rule for calling a result "supported") was written **before** any run.
At the first run, the code saved a fingerprint (SHA-256) of the plan file in `outputs/rtt_v2/integrity_before.json`.
The check below shows that the plan file today has the same fingerprint, so it was not changed after results came in.'''),
        code(r'''P = read(ROOT/'configs/rtt_v2_protocol.json')
print('Version:', P['version'], '| declared:', P['declared'])
print('\nResearch question:\n ', P['research_question'])
display(pd.DataFrame([(k, v) for k, v in P['methods'].items()], columns=['method', 'definition']).style.hide(axis='index'))
display(pd.DataFrame(P['primary_comparisons'], columns=['A', 'B', 'question']).assign(kind='primary'))
display(pd.DataFrame(P['secondary_comparisons'], columns=['A', 'B', 'question']).assign(kind='secondary'))
print('Engine:', {k: v for k, v in P['common_engine'].items() if k not in ('student_augmentation', 'randomness')})
print('Seeds:', P['seeds'], '| conditions:', P['conditions'])
print('\nDecision rule:', P['decision_rule'])
print('\nPseudo-label gate go/no-go rule (tested in Step 2):', P['r5_go_no_go']['rule'])
integ = read(ROOT/'outputs/rtt_v2/integrity_before.json')
print('\nConfig SHA-256 now      :', sha(ROOT/'configs/rtt_v2_protocol.json'))
print('Config SHA-256 at launch:', integ['config_sha256'])
assert integ['config_sha256'] == sha(ROOT/'configs/rtt_v2_protocol.json')
print('Frozen dataset files recorded at launch:', sum(map(len, integ['datasets'].values())))'''),
        md(r'''## 2. Restoration: per-channel vs shared transmission

A dusty image is modelled as $I = J\,t + A\,(1-t)$: the clean image $J$, seen through dust with transmission $t$
(1 = clear, 0 = fully hidden), mixed with the dust colour $A$. We estimate $t$ and $A$ from the image alone
(dark-channel style; settings in `configs/physics_adaptation_v1.json`). Transmission may differ per colour channel:

$$t_c(x) = \exp\big(-r_c\,\tau(x)\big),$$

where $\tau(x)$ is a smooth map of how much dust lies in front of each pixel, and $r_c$ says how strongly each colour
is dimmed (kept between 0.7 and 1.3). Restoration solves the model for the clean image: $\hat J = (I - A)/\max(t, 0.1) + A$,
clipped to $[0,1]$.

* **channel** (`rtt_channel`): uses the estimated $r_c$.
* **shared** (`rtt_shared`): sets $r_R = r_G = r_B = 1$ and keeps everything else **the same** ($\tau(x)$, $A$, smoothing and
  floors). Only the per-channel part changes, so comparing the two tests whether it matters.

"Dust dims blue more than red" is an assumption we test, not a fact. The estimator can also mistake object colour for dust,
so if *channel* wins, it shows the restoration is useful, not that the true dust physics was recovered.'''),
        code(r'''import inspect, rtt_v2
print(inspect.getsource(rtt_v2.transmission)); print(inspect.getsource(rtt_v2.physics_restore))'''),
        md('''## 3. Teacher views

The teacher makes pseudo-labels (detections with confidence > 0.7) on its **teacher view** of each image. The student always
learns on the raw dusty image. `enhance` is the non-physical control: a simple colour balance (gray world) followed by a
contrast boost (CLAHE). It tests whether the physics matters or any clean-up would do.'''),
        code(r'''print(inspect.getsource(rtt_v2.teacher_image))'''),
        md(r'''## 4. Student views ("degrade to learn")

The student view is added **before** the usual augmentation (flip, brightness, contrast, saturation, blur), not instead of it.

* **generic**: the usual augmentation only.
* **dtl0** ("Level 0" extra dust): $I' = I\,t^{k-1} + A(1 - t^{k-1})$ with one $t$ for the whole image, a fixed dust colour and
  strength $k$ between 1.05 and 1.25. It is kept small (blend ≤ 0.12, colour change ≤ 0.08). In practice it is a light,
  even blend toward the dust colour.
* **tint**: the control for dtl0. Same blend strength (same random draw), but toward a **random non-dust colour**
  (each channel between 0.2 and 0.9). If dtl0 beats tint, the dust colour matters; if they tie, any light tint works as well.

The random numbers depend only on (seed, batch, inner step, image position, stream), so every method gets the same draws.'''),
        code(r'''print(inspect.getsource(rtt_v2.tint_view)); print(inspect.getsource(rtt_v2.student_view))'''),
        md('''## 5. The learner and what it records

The learner (`RTTv2`) trains only 16 small adapters (211,702 parameters); the original detector weights stay frozen.
It uses pseudo-labels above 0.7, a teacher that is a slow moving average of the student (EMA 0.99), and the AdamW optimiser
(learning rate 1e-3) with 4 updates per batch of 4 images. Each batch is scored **before** the model learns from it,
with four sets of predictions:

| Role | Model | Input | Used for |
|---|---|---|---|
| `student_input` | student | raw | **primary metric** |
| `teacher_input` | teacher | raw | secondary |
| `teacher_view` | teacher | its teacher view | pseudo-label source |
| `student_restored` | student | channel-restored | does adaptation add to restoration alone? |

After the stream, the final student is also scored on 32 separate clean dev images, with no learning ("retention":
how much it forgot about clean images).'''),
        code(r'''print(inspect.getsource(rtt_v2.RTTv2.adapt_batch))'''),
        md('''## 6. Correctness checks (CPU only, a few seconds)

1. When all colour ratios are 1, *shared* and *channel* restoration give the same image.
2. The restoration formula recovers the clean image exactly when $t$ and $A$ are known (synthetic numbers).
3. Tint uses the same blend strength as Level 0 and stays within both limits.
4. The random draws are reproducible.
5. (Checked in Step 3) Our fast scoring code gives the same AP50 as the official COCO evaluator.

Checks 1, 3 and 4 use real dusty dev images, so they need the COCO data (see `Dataset/README.md`). Without it, the code
of this section and the next is skipped and the saved figure is shown instead.'''),
        code(r'''HAVE_DATA = (ROOT/'Dataset/COCO/acv-coco6/acv-coco6/data/processed/coco6/synth').is_dir()
if not HAVE_DATA:
  print('COCO data not found: skipping the checks (see Dataset/README.md to add it).')
else:
  from rtt_v2_experiment import Runner
  from rtt_v2 import physics_restore, transmission, student_view, tint_view
  from dust_validation import bgr_to_rgb, rgb_to_bgr
  from physics_teacher_student import make_physics_view
  R = Runner()
  ids, images = next(R.batches('moderate'))
  im = images[0]
  # 1. shared == channel when ratios are equal
  l1_flat = dict(R.l1, relative_attenuation_bounds=[1.0, 1.0])
  a = physics_restore(im, l1_flat, True); b = physics_restore(im, l1_flat, False)
  print('1. max |channel - shared| with r_c forced to 1:', int(np.abs(a.astype(int) - b.astype(int)).max()))
  assert np.abs(a.astype(int) - b.astype(int)).max() <= 1
  # 2. exact inversion with known t, A
  rng = np.random.default_rng(0); J = rng.uniform(0, 1, (8, 8, 3)).astype(np.float32)
  t = rng.uniform(.2, 1, (8, 8, 3)).astype(np.float32); A = np.array([.8, .65, .45], np.float32)
  I = J*t + A*(1 - t)
  print('2. inversion error:', float(np.abs((I - A)/t + A - J).max()))
  # 3. tint caps and shared Level-0 draw
  key = lambda s: np.random.default_rng(np.random.SeedSequence([2026, 0, 0, 0, s]))
  v0, info0 = student_view('dtl0', im, R.l0, key(8100), key(8200))
  vt, infot = student_view('tint', im, R.l0, key(8100), key(8200))
  print(f"3. Level-0 weight {info0['weight']:.4f} | tint uses {infot['l0_weight']:.4f} -> applied {infot['weight']:.4f}, colour {np.round(infot['colour'], 2)}")
  assert abs(info0['weight'] - infot['l0_weight']) < 1e-9 and infot['weight'] <= .12 + 1e-9
  assert np.abs(bgr_to_rgb(vt) - bgr_to_rgb(im)).max() <= .08 + 1/255
  # 4. reproducibility
  assert np.array_equal(student_view('tint', im, R.l0, key(8100), key(8200))[0], vt)
  print('4. keyed randomness reproducible: True')'''),
        md('''## 7. What each method sees (two dev images)

Columns: the raw dusty image, three teacher views, two student views, and the estimated transmission map (dark = dense dust).
The figure is saved as `outputs/report_figures/fig_step1_method_views.png`; without the COCO data, the saved copy is shown.'''),
        code(r'''if not HAVE_DATA:
  from IPython.display import Image as ShowImage
  display(ShowImage(filename=str(FIG/'fig_step1_method_views.png')))
else:
  from rtt_v2 import teacher_image
  rows = []
  for cond in ('moderate', 'severe'):
      ids, images = next(R.batches(cond)); rows.append((cond, ids[1], images[1]))
  titles = ['raw dusty', 'teacher: channel', 'teacher: shared', 'teacher: enhance', 'student: Level-0 dust', 'student: tint', 'estimated t (mean RGB)']
  fig, axes = plt.subplots(2, 7, figsize=(24, 7))
  for r_i, (cond, iid, im) in enumerate(rows):
      _, maps = physics_restore(im, R.l1, True, return_maps=True)
      key = lambda s: np.random.default_rng(np.random.SeedSequence([2026, 0, 0, 1, s]))
      views = [im, teacher_image('channel', im, R.l1), teacher_image('shared', im, R.l1), teacher_image('enhance', im, R.l1),
               student_view('dtl0', im, R.l0, key(8100), key(8200))[0], student_view('tint', im, R.l0, key(8100), key(8200))[0]]
      for c_i, v in enumerate(views):
          axes[r_i, c_i].imshow(v[..., ::-1]); axes[r_i, c_i].set_title(titles[c_i] if r_i == 0 else '', fontsize=11)
      h = axes[r_i, 6].imshow(maps['t'].mean(axis=2), cmap='magma', vmin=0, vmax=1)
      axes[r_i, 0].set_ylabel(f"{cond}\nimage {iid}\nr_c = {np.round(maps['ratios'], 2)}", fontsize=11)
      for ax in axes[r_i]: ax.set_xticks([]); ax.set_yticks([])
  fig.colorbar(h, ax=axes[:, 6], fraction=.05)
  plt.savefig(FIG/'fig_step1_method_views.png', dpi=130, bbox_inches='tight'); plt.show()'''),
        md('''## Summary

* The experiment plan was **fixed before the runs**: its fingerprint matches the one saved at the first run.
* The method's parts are in `scripts/rtt_v2.py` and pass the correctness checks above.
* **Next:** `Step2_Frozen_Diagnostics.ipynb` (how much each view helps the frozen detector, and whether bad pseudo-labels
  can be spotted), then `Step3_Main_Dev_Experiment.ipynb` (the main development experiment).'''),
    ]
    return cells


import revised_notebook_cells as _cells  # noqa: E402

BUILDERS = {'01': ('Step1_Protocol_and_Components.ipynb', nb01),
            '02': ('Step2_Frozen_Diagnostics.ipynb', lambda: _cells.nb02(SETUP)),
            '03': ('Step3_Main_Dev_Experiment.ipynb', lambda: _cells.nb03(SETUP)),
            '04': ('Step4_Final_Experiments.ipynb', lambda: _cells.nb04(SETUP))}


def build(key, execute=False):
    name, fn = BUILDERS[key]
    nb = nbf.v4.new_notebook(); nb.cells = fn()
    nb.metadata['kernelspec'] = dict(name='adv_cv_project', display_name='Python (adv_cv_project)', language='python')
    NB_DIR.mkdir(parents=True, exist_ok=True)
    path = NB_DIR/name
    if execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=-1, kernel_name='adv_cv_project', resources={'metadata': {'path': str(NB_DIR)}}).execute()
    nbf.write(nb, path)
    print('wrote', path)


if __name__ == '__main__':
    build(sys.argv[1], '--execute' in sys.argv)
