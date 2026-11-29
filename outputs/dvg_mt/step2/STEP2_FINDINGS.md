# Steps 2–3 findings: a mean teacher that improves real XWOD dust (post hoc, cross-validated, 28 Nov 2026)

**Sources**
- Results: `step2_report.json`, `selection.json`.
- Runs: `runs/<config>/fold<F>/seed<S>/`.
- Code: `../../scripts/rd_engine.py`, `../../scripts/s2_run.py`.

All numbers are online student AP50 on the XWOD sand/dust images (each image is scored before any update that uses it). **This work is post hoc, done after the R10 freeze and the R11 results.** It does not change the frozen R11 verdict (not supported on XWOD).

## Protocol

- **Folds.** The 265 images are split into two folds by leakage group: A has 133 images and 707 boxes, B has 132 and 706. Each fold is streamed in the frozen R11 order.
- **Tuning.** 11 configurations × 2 read-outs were each run once (seed 2026) on fold A and on fold B.
  - Also in the candidate list: the frozen detector and frozen 4-view fusion.
  - Selection rule: the highest AP50 on the tuning fold.
- **Testing.** The candidate chosen on fold A is run on fold B with seeds 2026–2028, and vice versa. Each run is compared with Generic MT run on the same fold stream with the same seeds.
- **Pooled score.** The two test folds together cover all 265 images, each image scored by a model tuned without its labels.
- **Statistics.** Paired scene bootstrap, 500 resamples per seed.
- **Engine check.** With the default configuration, the new engine reproduces R11 Generic MT on the full stream: 50.03 vs 50.22, within GPU noise.

## The chosen candidate: the same one on both folds

`union0.6_gate0.45 | tta`:
- **Union teacher.** Pseudo-labels come from the teacher on the raw image **and** on the channel-restored image, merged by class-aware NMS at IoU 0.5. The confidence threshold is 0.6 (Generic MT: 0.7).
- **Density gate.** Images with estimated mean transmission t > 0.45 (light dust) give no pseudo-labels, so the student learns only from denser images. That removed 66 of 133 images (fold A) and 61 of 132 (fold B).
- **Test-time fusion read-out.** Box-averaged fusion of the student's predictions on the raw image and on the restored image.
- **Unchanged:** the engine (AdamW 1e-3, K=4, EMA 0.99), the detector and the adapters.

Tuning ranking, top entries (seed 2026):

| Fold A | AP50 | Fold B | AP50 |
|---|---|---|---|
| union0.6_gate0.45, tta | **54.11** | union0.6_gate0.45, tta | **56.27** |
| union0.6_gate0.45, raw | 53.56 | thr0.6_k2_lr3e-4, tta | 55.66 |
| thr0.5, tta | 53.19 | k1, tta | 55.14 |
| Generic MT (base), raw | 49.91 | Generic MT (base), raw | 53.20 |
| Frozen | 48.01 | Frozen | 51.16 |

Each change on its own was **not** consistent across the folds:
- lower threshold: +2.5 on A, −5.4 on B;
- gate alone: about −0 on A, −6.5 on B;
- union alone: +1.5 to +2.0 on A, −2.2 on B.

Only the combination of union, threshold 0.6 and the gate was best on both folds. This fits Step 1:
- the union adds recall;
- the gate keeps light images, where adaptation hurt, from training the student.

## Test results (each fold scored by the candidate tuned on the other fold)

**Pooled, all 265 images** (mean of 3 seeds; per-seed paired 95% CIs)

| Arm | AP50 |
|---|---|
| Frozen detector | 48.52 |
| Generic MT, same fold streams | 49.86 |
| Generic MT + test-time fusion | 51.32 |
| Union + gate, raw read-out | 52.72 |
| **Union + gate + test-time fusion** | **53.91** |

| Comparison | s2026 | s2027 | s2028 | Mean |
|---|---|---|---|---|
| Selected − Frozen | +5.14 [+2.23, +8.10] | +5.25 [+2.23, +8.29] | +5.80 [+3.17, +8.57] | **+5.40** |
| Selected − Generic MT | +3.42 [+1.08, +5.89] | +4.55 [+0.71, +10.01] | +4.19 [+2.04, +6.56] | **+4.05** |
| Union+gate (raw) − Generic MT | +2.61 [+0.45, +4.89] | +3.34 [+0.09, +7.66] | +2.62 [+0.59, +5.24] | +2.86 |
| Union+gate (raw) − Frozen | +4.33 [+1.72, +6.89] | +4.04 [+1.20, +7.65] | +4.24 [+1.83, +6.97] | +4.20 |
| Selected − (Generic MT + fusion) | +2.22 [+0.25, +4.58] | +2.64 [−0.91, +6.50] | +2.93 [+0.48, +6.46] | +2.60 |

- **Against Frozen and against Generic MT, every seed's CI excludes 0.** The rule frozen in R10 for XWOD (seed-mean > 0 and every CI excluding 0) would count this as supported.
- **The teacher change alone (raw read-out) is also supported:** +2.9 over Generic MT and +4.2 over Frozen.
- **Test-time fusion adds about 1.2 more.**

**Per test fold** (seed mean)

| Tested on | Selected | Generic MT | Frozen | Comment |
|---|---|---|---|---|
| A (tuned on B) | 54.32 | 50.26 | 48.01 | Every CI excludes 0, against both |
| B (tuned on A) | 56.40 | 51.27 | 51.16 | Against Frozen, every CI excludes 0. Against Generic MT, no CI excludes 0, because Generic MT varies a lot by seed on B (47.6–53.2) |

## What this means

On real dust, physics helps when the restored image is used as an **extra** teacher view and a density estimate decides **when** to learn. Replacing the teacher's input with the restored image, as RT-Channel does, did not help.

Compared with the R11 baseline on real dust, this lifts the online detector from 48.5 (frozen) and 49.6 (Generic MT) to about 53.9 AP50. That closes roughly 70% of the gap to the oracle ceiling of 56.1.

## Step 4 update (see `../step4/STEP4_FINDINGS.md`)

- **One full stream.** On a single 265-image stream the gain is smaller: +1.5 raw and +2.6 tta over Generic MT, and +2.5 and +3.6 over Frozen; most seed CIs include 0. Clean retention is −4.3, against −2.3 for Generic MT.
- **Matched controls.** Neither physics ingredient beats its control: an enhancement second view and a contrast gate do about as well. A random gate recovers most of the gain.
- **Synthetic COCO.** The candidate matches RT-Channel in dense dust, equals Frozen on clean images, and is near Frozen on mild. With fusion it is the best at every level.

## Caveats (state them in the report)

1. **Post hoc.** The configuration was chosen after seeing the R11 results and tuned with XWOD labels, though always on the other fold. This is a cross-validated estimate, not a frozen held-out test. A fresh real-dust set (e.g. DAWN sand) would be the clean confirmation.
2. **The grid was small** (11 configurations × 2 read-outs). The winner was the same on both folds, which lowers but does not remove the risk of a lucky choice.
3. **No matched controls yet.** It is not yet tested whether the *physics* restoration matters, or whether any second view would do. Needed:
   - union with the enhancement view instead of the channel-restored view;
   - a gate on a non-physical darkness/contrast score instead of the estimated t.
4. **Not measured yet:**
   - clean retention after adaptation;
   - behaviour on the synthetic COCO streams (does the gate stop learning there, since synthetic moderate and severe images have low t?);
   - runtime (the union teacher and fusion add one restoration and two extra forward passes per image).
5. **Three seeds on the same images** are not independent datasets.
6. **Fold A has a group of 65 near-duplicate images.**
