# Step 1 findings: headroom on real XWOD sand/dust (post hoc, 28 Nov 2026)

**Sources**
- Offline diagnostics: `offline_diagnostics.json`, from the saved R11 predictions.
- Oracle runs: `oracle/seed2026`, `oracle/seed2027`.
- Folds: `../../../configs/folds_v1.json` (A: 133 images, B: 132).

All numbers are AP50 on the 265 images, scored online (each image is scored before any update that uses it).

## 1. Ceiling: perfect pseudo-labels with the same engine

| Arm | All | Fold A | Fold B | First half | Second half |
|---|---|---|---|---|---|
| Frozen | 48.52 | 48.01 | 51.16 | 40.69 | 54.53 |
| Generic MT (seed mean) | 49.55 | 51.09 | 46.51 | 41.70 | 56.36 |
| **Oracle (true boxes), seed 2026 / 2027** | **56.17 / 56.08** | 58.78 (s2026) | 53.04 (s2026) | 47.79 | 64.33 |

- **The engine can learn real dust.** With perfect labels it gains about +7.6 over Frozen, in both folds and in both halves of the stream.
- Scoring the adapted model once more on all 265 images afterwards gives 65.3, but that model has seen their labels, so this number is not fair. It shows capacity only.
- **The limit is label quality, not the engine.**

Where the oracle gains come from (seed 2026 vs Frozen):
- by class: truck 29.1 → 53.1, person 64.7 → 75.7, car 74.0 → 79.1;
- by size: small 38.4 → 45.4, medium 37.0 → 41.4, large 60.1 → 69.8;
- recall at confidence 0.5 rises from 0.57 to 0.70.

Part of the truck gain is probably learning XWOD's labelling convention for trucks. Pseudo-labels from a COCO teacher cannot teach that.

## 2. The teacher on real dust

- **Pseudo-label precision and recall by confidence threshold (raw teacher):**

  | Threshold | Precision | Recall |
  |---|---|---|
  | 0.5 | 0.78 | 0.57 |
  | 0.7 | 0.86 | 0.49 |
  | 0.8 | 0.91 | 0.43 |

  On synthetic severe dust the recall at 0.7 was 0.08. The teacher already sees most large objects here, so this is not the same bottleneck.
- **Restoring the teacher's view does not raise its recall** (0.50 at 0.7).
- **Fusing raw and channel-restored predictions with NMS** raises recall to 0.61 at 0.5, but precision falls to 0.72.
- **Most remaining errors are small objects and wrong classes:**
  - 63% of small objects are missed at 0.5;
  - false positives at 0.5: 104 poorly localised, 81 wrong class, 37 background.

## 3. Restoration and adaptation by dust density (estimated-t tertiles, about 88 images each)

| Arm | Dense (t ≤ 0.40) | Middle | Light (t > 0.49) |
|---|---|---|---|
| Frozen | 43.7 | 61.2 | 54.0 |
| Front end (channel) | 43.7 | 63.3 | 52.7 |
| Generic MT | **51.2** | **67.1** | 50.2 |
| RT-Channel | 45.0 | 63.2 | 51.2 |

- **Adaptation helps dense and middle images** (Generic MT +7.5 and +5.9 over Frozen) and **hurts light ones** (−3.8). This suggests gating updates on the estimated density.
- **Restoration alone does not help even on the densest images.**

## 4. Test-time fusion of views (no learning)

| Fusion | All | Fold A | Fold B |
|---|---|---|---|
| Frozen (single view) | 48.52 | 48.01 | 51.16 |
| Raw + channel, box averaging | 50.59 | 50.85 | 48.91 |
| Raw + all three restorations, box averaging | 51.71 | 52.15 | 50.18 |
| Raw + all, NMS 0.5 | 50.99 | 52.56 | 49.07 |

- Overall gain is about +3, but it is positive on fold A only. On fold B every fusion is below Frozen.
- It is worth testing, but it is not reliable yet.

## Conclusion for Step 2

- **There is about 7.6 AP50 of headroom.**
- The levers that the data support:
  1. **better pseudo-labels:** more recall at similar precision, for example a fused teacher and a lower threshold;
  2. **adapt only when the dust is dense enough:** density-gated updates;
  3. **less damage on light images:** a gentler engine.
- Restoring the teacher's view, the main synthetic-dust lever, does not help on this dataset.
