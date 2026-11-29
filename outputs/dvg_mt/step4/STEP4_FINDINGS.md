# Step 4 findings: retention, synthetic check and matched controls for the real-dust candidate (28 Nov 2026)

**The candidate.**
- **Union teacher:** pseudo-labels from the raw and the channel-restored views, merged by NMS, threshold 0.6.
- **Density gate:** images with estimated mean t > 0.45 give no pseudo-labels.
- **Test-time fusion ("tta"):** the student's raw and restored predictions are combined at output.

**Sources and setup**
- Code: `../../scripts/s4_checks.py`. Results: `step4_report.json`, `full_stream_paired.json`, `runs/`.
- 33 runs, 3 seeds each, run with two GPU workers.
- Paired scene bootstrap, 500 resamples per seed.
- Post hoc, like Steps 2–3.

## 1. Full XWOD stream: one 265-image stream in R11 order, as one would deploy it

All numbers below are descriptive, because the configuration was chosen on these images.

| Arm | AP50 raw | AP50 tta | Clean retention (47 probe scenes) |
|---|---|---|---|
| Frozen (R11) | 48.52 | – | – |
| Generic MT (R11) | 49.55 | – | −2.33 |
| RT-Channel (R11) | 47.26 | – | −2.95 |
| **Candidate** | **51.00** | **52.13** | **−4.26** |

Retention per seed: −3.85, −4.62, −4.30; every CI is below 0.

Differences on the full stream (seed means):

| Comparison | Raw | tta | Significance |
|---|---|---|---|
| Candidate − Generic MT | +1.45 | +2.58 | 1 of 6 seed CIs excludes 0 (tta, s2028) |
| Candidate − Frozen | +2.48 | +3.61 | No seed CI excludes 0 |

- **The gain is real but smaller than the fold estimate.** On half-length fold streams it was +4.1 over Generic MT and +5.4 over Frozen; here it is about +1.5 to +2.6 over Generic MT.
- **The candidate also costs more on clean images:** −4.3 vs −2.3 for Generic MT.
- **Likely reason: drift over a long stream.** The candidate trains on fewer images (127 gated out of 265) but at a lower threshold. It does better on two short streams than on one long one.
- A periodic reset, or a stronger EMA, would be the natural next fix. It is not tested here.

**Runtime:**
- candidate: 1.09–1.22 s per image;
- R11 Generic MT and RT-Channel: 1.50–1.56 s per image;
- frozen detector: 0.07 s per image.

All runs shared the GPU with a second worker. The candidate is not slower than Generic MT, because gated images skip the update steps.

## 2. Synthetic check: held-out COCO eval, 92 scenes per level, same seeds and streams as R11

| Level | Frozen | Front end | Generic MT | RT-Channel | **Candidate raw** | **Candidate tta** | Gated | Retention: candidate / RT-Channel |
|---|---|---|---|---|---|---|---|---|
| Clean | 71.24 | 69.81 | 67.73 | 67.67 | **71.24** | 71.61 | 92/92 | 0.00 / −3.45 |
| Mild | 63.14 | 64.73 | 59.25 | 60.81 | **62.92** | **65.45** | 57/92 | −1.95 / −2.91 |
| Moderate | 40.11 | 52.01 | 40.61 | 46.92 | **46.74** | **53.20** | 27/92 | −1.80 / −0.82 |
| Severe | 15.55 | 28.54 | 17.90 | 26.83 | **27.13** | **34.17** | 6/92 | −0.58 / −0.92 |

**Candidate (raw) minus Generic MT** (seed means):
- clean +3.52, mild +3.67, moderate +6.13, severe +9.24;
- **all 12 seed CIs exclude 0.**

**Candidate (raw) minus RT-Channel:**
- clean +3.57 (every CI excludes 0);
- mild +2.11 (1 of 3 CIs excludes 0);
- moderate −0.18 and severe +0.30 (no CI excludes 0).

What this shows:
- **In dense synthetic dust the candidate matches RT-Channel.** The gate lets almost every image train (6 of 92 gated in severe).
- **In clean and mild dust the gate removes the harm adaptation caused in R11.**
  - On clean images it gates everything, so it equals the frozen detector exactly, with no clean-image cost.
  - On mild it is within 0.2 of Frozen. Every R11 adaptive arm lost 2–4 points there.
- **With test-time fusion it is the best system at every dust level** in this project:
  - moderate 53.20 vs 52.01 for the front end;
  - severe 34.17 vs 28.54.

  This is descriptive: the tta read-out was chosen on XWOD folds, not on COCO.
- **The gate thresholds were never tuned on COCO.** The 0.45 cut came from the XWOD folds.

## 3. Matched controls (folds A+B pooled, 265 images, 3 seeds; candidate runs from Step 3)

| Control | What changes | Control raw | Control tta | Candidate − control, raw | Candidate − control, tta |
|---|---|---|---|---|---|
| Enhance view | Gray-world + CLAHE replaces physics restoration, in the union teacher and in the fusion | 51.77 | 53.56 | +0.95 (no CI excludes 0) | +0.35 (no CI excludes 0) |
| Contrast gate | Gate on gray-level contrast instead of estimated t; same gated fraction (48%); the two gates agree on 58% of images | 52.23 | 53.55 | +0.49 (1 of 3 CIs excludes 0) | +0.36 (no CI excludes 0) |
| Random gate | A random 48% of images gated | 51.29 | 52.56 | +1.43 (no CI excludes 0) | +1.35 (1 of 3 CIs excludes 0) |
| *Candidate* | – | *52.72* | *53.91* | – | – |
| *Generic MT, same folds* | – | *49.86* | *51.32* | – | – |

- **Neither physics ingredient is supported against its matched control.**
  - A plain-enhancement second view does about as well as the physics-restored view.
  - A non-physics contrast gate does about as well as the transmission gate.
- **Even a random gate gets most of the way** (51.29 vs 49.86 for Generic MT). Training on fewer images, at a lower threshold with a second view, is itself much of the gain.
- The transmission gate beats random by +1.4 on average, but this is not significant per seed.
- **This matches the rest of the project.** The useful ingredients are generic:
  - a second teacher view that raises recall;
  - learning less from images where adaptation does not help.

  The dust-physics specifics are not shown to matter.

## 4. Bottom line for the report

1. **Real dust.** An online mean teacher with a two-view union teacher, a density gate and test-time fusion improves on Frozen and on Generic MT.
   - Cross-validated over the two folds: +5.4 over Frozen and +4.1 over Generic MT; every seed's CI excludes 0.
   - On one full stream the gain is smaller (+2.5 to +3.6 over Frozen, CIs include 0), and retention is worse (−4.3).
2. **Synthetic dust.** The same configuration keeps RT-Channel's gain in dense dust and removes the clean and mild harm. With fusion it is the best system at every level.
3. **The physics-specific parts do not beat matched non-physics versions.** Report the method as "a second view plus selective adaptation". The physics restoration and transmission estimate are *one working instantiation*, not a demonstrated requirement.
4. **Everything here is post hoc.**
   - Report it in its own section, after the frozen R11 result.
   - Give the cross-validated and the full-stream numbers side by side.
   - Name a fresh real-dust set (e.g. DAWN) as the needed confirmation.
