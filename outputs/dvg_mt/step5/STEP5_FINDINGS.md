# Step 5: drift ablation (post hoc; tried, not adopted)

**Question.** On the single full 265-image stream, the selected method (union teacher + density gate + fusion) forgot clean accuracy: retention −4.26. Its gain over Generic MT was smaller than on the fold streams. Do standard drift fixes help?

**Setup.**
- **Stream.** The same full stream and the same 3 seeds (2026–2028) as Step 4.
- **Variants:**
  - reset of student and teacher adapters (and the AdamW state) to the source every 64 images;
  - the same reset every 132 images;
  - a slower teacher (EMA 0.995).
- **Retention.** Scored on the clean probe just before each reset, using the `on_reset` hook, and at the end.
- **Statistics.** Paired scene bootstrap, 500 resamples.
- **Code and data.** `scripts/s5_reset.py`, writing `step5_report.json`.

## Results

| Variant | AP50 raw / tta (3-seed mean) | tta − no reset, per seed [95% CI] | raw − no reset, per seed | Retention |
|---|---|---|---|---|
| No reset | 51.00 / 52.13 | — | — | −4.26 |
| Reset every 64 | 51.28 / 53.07 | +0.97 [−1.49, +3.20]; +1.44 [−1.27, +4.34]; +0.42 [−1.32, +2.98] | +0.12; +0.84; −0.13 (all CIs include 0) | −2.07 mean before each reset (worst segment about −4.1) |
| Reset every 132 | 50.70 / 52.19 | +0.73 [−1.93, +2.69]; −0.07 [−1.55, +1.99]; −0.45 [−2.46, +1.60] | +0.07; −0.24; −0.73 | −2.76 mean before each reset |
| EMA 0.995 | 50.99 / 51.99 | −0.84 [−3.38, +1.07]; +0.79 [−0.58, +3.10]; −0.34 [−1.38, +1.66] | −0.58; +0.75; −0.20 | −3.29 |

The retention printed after the last reset (−0.55 for reset-64, 0.00 for reset-132) only measures the short final segment. It is not used.

## What it means

1. **No measurable AP50 gain.** Every CI against no reset includes 0. Reset-64 is about +0.9 with fusion and +0.3 raw.
2. **Forgetting is roughly halved by reset-64,** from −4.3 to about −2.1 before each reset. The last segment still reaches about −4: the forgetting builds up within a segment.
3. **Resetting less often, or slowing the teacher, does not help.**
4. **Reporting.** Put it in the post-hoc ablation table as "tried, not adopted". In the Discussion, treat it as a cheap way to limit forgetting on long streams, not as part of the method. It was chosen and scored on the same images.
