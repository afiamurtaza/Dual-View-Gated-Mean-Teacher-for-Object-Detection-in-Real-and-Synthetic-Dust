# DVG-MT results (Step 5)

This folder holds the saved results for **DVG-MT (Dual-View Gated Mean Teacher)**, the model our report proposes. Its code is in `scripts/` and its notebook is `notebooks/Step5_DVG_MT_Main_Model.ipynb`, which only reads these files.

**What it is.** DVG-MT adapts a COCO-pretrained Faster R-CNN online to unlabelled dusty images, using a mean teacher with 16 small adapters. It adds three parts:
1. **Dual-view teacher:** pseudo-labels merged from the teacher on the raw image and on an image-only physically restored copy (threshold 0.6, class-aware NMS).
2. **Density gate:** no pseudo-labels for light-dust images (mean estimated transmission > 0.45).
3. **Test-time fusion:** the output fuses the student's detections on the raw and the restored image.

**Main results:**

| Test | Result |
|---|---|
| Real sand/dust, 265 XWOD images, grouped 2-fold cross-validation, 3 seeds | **53.9 AP50**, against 48.5 for Frozen and 49.9 for Generic MT; every seed's CI excludes 0 |
| Synthetic dust (COCO eval, no tuning) | **Best system at every level**: clean 71.6, mild 65.5, moderate 53.2, severe 34.2 |

**Where to read more:** the notebook `notebooks/Step5_DVG_MT_Main_Model.ipynb` shows every result with a short reading; each `step*/STEP*_FINDINGS.md` below explains one experiment in detail. The earlier design (restore-to-teach) is in Steps 1 to 4.

## Rules this study followed

- **Read-only use of the earlier design.** The DVG-MT scripts only *read* `outputs/final_v1` (the earlier design's frozen runs) and `Dataset/`. They write only to `outputs/dvg_mt/` and `outputs/report_figures/`; `rd_common.save()` refuses any other path.
- **No tuning on test images.** XWOD labels are used for scoring, for the diagnostic oracle, and for choosing settings on the *other* fold. They are never used inside adaptation.

## Experiments, in the order they were run

| Step | What | Output (in this folder) | Findings |
|---|---|---|---|
| 0 | Grouped 2-fold split of the 265 XWOD images by `leakage_group`. A: 133 images / 707 boxes; B: 132 / 706 | `configs/folds_v1.json` (project root) | – |
| 1 | Diagnostics of the earlier design on real dust: oracle ceiling, teacher recall, light vs dense images | `step1/` | `step1/STEP1_FINDINGS.md` |
| 2–3 | 11-setting grid on each fold, selection, cross-fold test with 3 seeds. DVG-MT won on both folds | `step2/` | `step2/STEP2_FINDINGS.md` |
| 4 | Long stream with retention; synthetic COCO; matched physics controls; comparisons with RT-Channel and the front end (`s4b_compare.py`) | `step4/` | `step4/STEP4_FINDINGS.md` |
| 5 | Drift variants: reset every 64 or 132 images, EMA 0.995 (tried, not adopted) | `step5/` | `step5/STEP5_FINDINGS.md` |

The findings files keep the working names used at the time: "union teacher + gate" is DVG-MT without fusion, and "+ fusion" / "tta" is DVG-MT. They also keep the old folder name `RealDust_Study/`, which is now this folder.

## Code (all in `scripts/`)

| File | Purpose |
|---|---|
| `rd_common.py` | Paths, readers, AP50, matching; the write guard |
| `rd_engine.py` | **The DVG-MT learner** (`RDTeacherStudent`): dual-view teacher, gate, controls, reset |
| `s1_offline.py` | Step 1 diagnostics, and `fuse()`, **the test-time fusion** |
| `s1_oracle.py` | Oracle ceiling (true labels in place of pseudo-labels) |
| `s0_folds.py`, `s2_run.py` | Folds; tuning, selection and cross-fold test |
| `s4_checks.py`, `s4b_compare.py` | Long stream, synthetic test, controls, comparisons with the earlier design |
| `s5_reset.py` | Drift variants |
| `s6_figures.py` | Report figures, written to `outputs/report_figures/` |
| `s6b_data_figure.py` | Data figure (Section IV): synthetic levels on one COCO eval scene, four XWOD images by estimated-t percentile, and the XWOD estimated-t histogram; rule-based selection logged in `outputs/report_figures/fig_data_real_vs_synthetic.selection.json` |
| `s6c_failure_examples.py` | Discussion figure: Frozen vs DVG-MT (seed 2026, fused, held-out fold) on four XWOD images chosen by fixed rules; selection logged in `outputs/report_figures/fig_failure_examples.selection.json` |
| `build_dvgmt_notebook.py` | Builds and runs the Step 5 notebook. Its Section 1b draws the training and accuracy curves (`outputs/report_figures/fig_training_curves.pdf`) from the per-batch logs of the Step 2–3 runs |

## Run

Use the `adv_cv_project` environment, from `scripts/`:

```
python s0_folds.py
python s1_offline.py
python s1_oracle.py --seeds 2026 2027
python s2_run.py prepare; python s2_run.py smoke; python s2_run.py tune; python s2_run.py select; python s2_run.py test; python s2_run.py report
python s4_checks.py prepare; python s4_checks.py run; python s4_checks.py report; python s4b_compare.py
python s5_reset.py run; python s5_reset.py report
python s6_figures.py; python build_dvgmt_notebook.py
```
