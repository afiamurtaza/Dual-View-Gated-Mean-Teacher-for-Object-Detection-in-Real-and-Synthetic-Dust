# Dual-View Gated Mean Teacher: Online, Source-Free Object Detection in Real and Synthetic Dust

**Maleeha Fatima (g00112189) · Aya Eissa (g00107537) · Afia Murtaza (g00111393)**

Object detectors trained on clear images lose much of their accuracy in sand and dust. This project adapts a
COCO-trained Faster R-CNN **online, while it runs**, using only the unlabelled dusty images it sees, and tests it on
synthetic dust (COCO) and on real sand/dust photos (XWOD).

Our proposed model is **DVG-MT (Dual-View Gated Mean Teacher)**. It is a mean teacher that trains only 16 small adapters
and adds three things:

1. **Dual-view teacher:** pseudo-labels come from the teacher's detections on the raw image *and* on a physically
   restored (de-dusted) copy, merged with class-aware NMS.
2. **Density gate:** images with light dust (mean estimated transmission above 0.45) give no pseudo-labels, so the model
   does not learn where there is little to gain.
3. **Test-time fusion:** the final output fuses the student's detections on the raw and the restored image.

DVG-MT grew out of an earlier design, **restore-to-teach (RT-Channel)**, where the teacher sees only the restored image.
That design works well on dense synthetic dust but does not transfer to real dust (Steps 1–4 below).

---

## Research Questions

| # | Question | Where |
|---|---|---|
| RQ1 | Does DVG-MT improve detection on **real** sand/dust? | Step 5, sections 1–2 |
| RQ2 | Does it also work on **synthetic** dust, with no re-tuning? | Step 5, section 3 |
| RQ3 | **Which parts** matter, and is the dust physics needed? | Step 5, sections 4–5 |
| RQ4 | What does it **cost** over a long stream (forgetting)? | Step 5, sections 2 and 6 |

---

## Key Results (AP50; mean of 3 seeds)

**Real sand/dust (XWOD, 265 images).** Settings are chosen on one fold and tested on the other (grouped 2-fold
cross-validation), and the two test folds are pooled.

| Method | AP50 |
|---|---|
| Frozen detector (no adaptation) | 48.5 |
| Generic MT (plain mean teacher) | 49.9 |
| DVG-MT without fusion | 52.7 |
| **DVG-MT** | **53.9** |
| Oracle (same engine trained on the true labels; reference only) | 56.1 |

DVG-MT is +5.4 over Frozen and +4.1 over Generic MT, and every seed's 95% confidence interval excludes 0.
On one long stream of all 265 images the gain over Generic MT shrinks to about +2.6, and the model forgets about
4.3 AP50 on clean images. This drift is the main weakness.

**Synthetic dust (92 held-out COCO images per level; settings unchanged from XWOD).**

| Method | clean | mild | moderate | severe |
|---|---|---|---|---|
| Frozen detector | 71.2 | 63.1 | 40.1 | 15.6 |
| Front end (frozen detector on restored images) | 69.8 | 64.7 | 52.0 | 28.5 |
| Generic MT | 67.7 | 59.2 | 40.6 | 17.9 |
| RT-Channel (earlier design) | 67.7 | 60.8 | 46.9 | 26.8 |
| **DVG-MT** | **71.6** | **65.5** | **53.2** | **34.2** |

**Earlier design (restore-to-teach).** On synthetic dust, RT-Channel beats Generic MT by +6.3 (moderate) and +8.9
(severe), because the restored teacher finds more objects. On real XWOD dust it is 1.3 below Frozen, which is not
significant. The per-channel "dust physics" parts never beat their simple, non-physical controls.

---

## Repository Structure

```
.
├── README.md                                   # This file
├── requirements.txt                            # Python packages (see Setup)
│
├── notebooks/                                  # Run in order; Steps 1–5 only read saved results
│   ├── Step0_XWOD_Preprocessing.ipynb          # Cleans the raw XWOD dust data (only to rebuild the data)
│   ├── Step1_Protocol_and_Components.ipynb     # Earlier design: the plan fixed before any run, and each part explained
│   ├── Step2_Frozen_Diagnostics.ipynb          # Earlier design: which image view helps the frozen detector
│   ├── Step3_Main_Dev_Experiment.ipynb         # Earlier design: development experiment (72 runs)
│   ├── Step4_Final_Experiments.ipynb           # Earlier design: held-out COCO and real XWOD tests
│   └── Step5_DVG_MT_Main_Model.ipynb           # DVG-MT, our main model: all results (RQ1–RQ4)
│
├── scripts/                                    # All code (main files below; full list in the File & Folder Reference)
│   ├── rd_engine.py                            # DVG-MT learner: dual-view teacher, density gate
│   ├── s1_offline.py                           # Test-time fusion (fuse()) and real-dust diagnostics
│   ├── s2_run.py                               # DVG-MT tuning, selection and cross-fold test on XWOD
│   ├── rtt_v2.py                               # Earlier design: restoration, teacher and student views, learner
│   ├── rtt_v2_experiment.py                    # Earlier design: development runs (Step 3)
│   ├── final_experiment.py                     # Earlier design: held-out runs (Step 4)
│   ├── yoo_reference.py                        # Faster R-CNN with the 16 adapters (shared by all methods)
│   ├── coco_project.py                         # Data paths, image loading, source checkpoint
│   ├── xwod_preprocessing.py                   # XWOD cleaning pipeline (Step 0)
│   └── build_*.py                              # Rebuild the notebooks
│
├── configs/                                    # Fixed settings read by the code
│   ├── rtt_v2_protocol.json                    # The experiment plan, fixed before the Step 3 runs
│   ├── final_freeze_v1.json                    # The frozen methods and data for Step 4
│   ├── folds_v1.json                           # The two XWOD folds used by DVG-MT
│   └── ...                                     # Engine, restoration, class map, gate controls, XWOD review decisions
│
├── outputs/                                    # Saved results → see outputs/README.md
│   ├── dvg_mt/                                 # DVG-MT results (Step 5) → see outputs/dvg_mt/README.md
│   ├── final_v1/                               # Earlier design, held-out runs (Step 4)
│   ├── rtt_v2/                                 # Earlier design, development runs (Step 3)
│   ├── r4_r5_diagnostics_v1/                   # Frozen-detector diagnostics (Step 2)
│   ├── report_figures/                         # Every figure in the report
│   ├── dev_ground_truth/                       # Labels of the COCO dev images, used to score Step 3 re-runs
│   └── xwod_audit/  coco_readiness/  ...       # XWOD audit records, COCO streams, checkpoint record
│
└── Dataset/                                    # How to get and rebuild the data → see Dataset/README.md
    ├── COCO/acv-coco6/acv-coco6/               # COCO six-class preparation code, synthetic dust, splits, streams
    └── XWOD/                                   # Our XWOD split lists and weather labels
```

The images are not in the repository; `Dataset/README.md` explains how to download and rebuild them.

---

## File & Folder Reference

### Notebooks

| File | Purpose |
|---|---|
| [`Step0_XWOD_Preprocessing.ipynb`](notebooks/Step0_XWOD_Preprocessing.ipynb) | Turns the raw XWOD dust download into the cleaned real-dust test set: fixes labels, removes duplicate photos, makes grouped splits. Needed only to rebuild the data. |
| [`Step1_Protocol_and_Components.ipynb`](notebooks/Step1_Protocol_and_Components.ipynb) | Shows the experiment plan fixed before any run, explains each part of restore-to-teach with its equation, and runs quick correctness checks. |
| [`Step2_Frozen_Diagnostics.ipynb`](notebooks/Step2_Frozen_Diagnostics.ipynb) | Scores the frozen detector on each image view and tests whether wrong pseudo-labels can be spotted. |
| [`Step3_Main_Dev_Experiment.ipynb`](notebooks/Step3_Main_Dev_Experiment.ipynb) | The earlier design's development experiment: 6 methods × 4 dust levels × 3 seeds. |
| [`Step4_Final_Experiments.ipynb`](notebooks/Step4_Final_Experiments.ipynb) | The earlier design, frozen, on held-out COCO images and real XWOD dust. |
| [`Step5_DVG_MT_Main_Model.ipynb`](notebooks/Step5_DVG_MT_Main_Model.ipynb) | DVG-MT, our main model: real dust, synthetic dust, ablations, controls, drift, training curves and report figures. |

### Scripts

All code is in `scripts/`. The table is ordered by the step it belongs to.

| Used in | File | Purpose |
|---|---|---|
| **Step 5 (DVG-MT)** | [`rd_engine.py`](scripts/rd_engine.py) | The DVG-MT learner: dual-view teacher, density gate, and the control variants. |
|  | [`s1_offline.py`](scripts/s1_offline.py), [`s1_oracle.py`](scripts/s1_oracle.py) | Test-time fusion (`fuse()`) and real-dust diagnostics; the oracle ceiling (same engine trained on the true labels). |
|  | [`s0_folds.py`](scripts/s0_folds.py), [`s2_run.py`](scripts/s2_run.py) | Grouped 2-fold split of the 265 XWOD images; tuning, selection and cross-fold test with 3 seeds. |
|  | [`s4_checks.py`](scripts/s4_checks.py), [`s4b_compare.py`](scripts/s4b_compare.py), [`s5_reset.py`](scripts/s5_reset.py) | Long stream, synthetic dust, physics controls, comparisons with RT-Channel, and the drift variants. |
|  | [`s6_figures.py`](scripts/s6_figures.py), [`s6b_data_figure.py`](scripts/s6b_data_figure.py), [`s6c_failure_examples.py`](scripts/s6c_failure_examples.py) | Report figures: results, the data figure and failure examples. |
|  | [`rd_common.py`](scripts/rd_common.py) | Shared paths, readers, AP50 and matching; writes only to `outputs/dvg_mt/` and `outputs/report_figures/`. |
| **Steps 1–4 (earlier design)** | [`rtt_v2.py`](scripts/rtt_v2.py), [`restore_to_teach.py`](scripts/restore_to_teach.py) | Restore-to-teach: restoration (per-channel and shared), teacher and student views, the learner. |
|  | [`r4_r5_diagnostics.py`](scripts/r4_r5_diagnostics.py) | Frozen-detector diagnostics (Step 2). |
|  | [`rtt_v2_experiment.py`](scripts/rtt_v2_experiment.py) | Runs and reports the development experiment (Step 3). |
|  | [`final_freeze.py`](scripts/final_freeze.py), [`final_experiment.py`](scripts/final_experiment.py) | Freezes methods and data, then runs and reports the held-out experiments (Step 4). |
| **All steps (shared)** | [`yoo_reference.py`](scripts/yoo_reference.py) | Faster R-CNN R50-FPN with the 16 adapters (port of Yoo et al., CVPR 2024); loads the source checkpoint. |
|  | [`teacher_student.py`](scripts/teacher_student.py), [`physics_teacher_student.py`](scripts/physics_teacher_student.py) | The generic mean-teacher engine (Generic MT) and the image-only physics views. |
|  | [`coco_project.py`](scripts/coco_project.py), [`dust_validation.py`](scripts/dust_validation.py) | Data paths, image-only loading, evaluator setup, checkpoint download; dust physics and colour conversions. |
|  | [`fast_bootstrap.py`](scripts/fast_bootstrap.py), [`dev_comparison.py`](scripts/dev_comparison.py), [`diagnostics_a1_a3.py`](scripts/diagnostics_a1_a3.py), [`step4_source_data.py`](scripts/step4_source_data.py) | Confidence intervals, evaluation and pseudo-label quality helpers, source-data preparation for the adapters. |
| **Step 0 (XWOD data)** | [`xwod_preprocessing.py`](scripts/xwod_preprocessing.py), [`test_xwod_preprocessing.py`](scripts/test_xwod_preprocessing.py) | The XWOD cleaning pipeline run by the Step 0 notebook, and its tests. |
|  | [`audit_xwod.py`](scripts/audit_xwod.py), [`analyze_xwod_similarity.py`](scripts/analyze_xwod_similarity.py), [`finalize_xwod_audit.py`](scripts/finalize_xwod_audit.py), [`xwod_report_template.html`](scripts/xwod_report_template.html) | The XWOD audit: duplicates, similar photos, label checks and the audit report. |
| **Notebook builders** | [`build_xwod_notebook.py`](scripts/build_xwod_notebook.py), [`build_revised_notebooks.py`](scripts/build_revised_notebooks.py), [`revised_notebook_cells.py`](scripts/revised_notebook_cells.py), [`revised_notebook_interpretations.json`](scripts/revised_notebook_interpretations.json), [`build_dvgmt_notebook.py`](scripts/build_dvgmt_notebook.py) | Build the Step 0, Step 1–4 and Step 5 notebooks (commands below). |
| **Setup** | [`setup_detectron2_windows.ps1`](scripts/setup_detectron2_windows.ps1), [`adv_cv_isolation.py`](scripts/adv_cv_isolation.py) | Build Detectron2 on Windows and register the Jupyter kernel. |

### Configs

| File | Purpose |
|---|---|
| [`rtt_v2_protocol.json`](configs/rtt_v2_protocol.json) | The Step 3 experiment plan (methods, comparisons, seeds, decision rule), fixed before the runs. |
| [`final_freeze_v1.json`](configs/final_freeze_v1.json) | The methods, data and streams frozen for Step 4. |
| [`folds_v1.json`](configs/folds_v1.json) | The two grouped XWOD folds used by DVG-MT. |
| [`gate_controls_v1.json`](configs/gate_controls_v1.json) | Cut-off for the contrast-gate control, set from unlabelled images so it skips the same share of images (48%) as the density gate. |
| [`generic_teacher_student_v1.json`](configs/generic_teacher_student_v1.json) | Shared mean-teacher engine settings. |
| [`physics_adaptation_v1.json`](configs/physics_adaptation_v1.json) | Dust estimator and restoration settings. |
| [`dataset_class_mapping.json`](configs/dataset_class_mapping.json) | The six classes and their ids in COCO, Detectron2 and XWOD. |
| [`xwod_review_overrides.json`](configs/xwod_review_overrides.json) | Review decisions used by the Step 0 notebook. |

### Results

| Path | Purpose |
|---|---|
| [`outputs/`](outputs/README.md) | All saved results; its README lists each folder and what is included. |
| [`outputs/dvg_mt/`](outputs/dvg_mt/README.md) | DVG-MT results; its README lists every experiment, its code and how to re-run it. |
| [`outputs/final_v1/`](outputs/final_v1) | Earlier design, held-out results (Step 4). |
| [`outputs/rtt_v2/`](outputs/rtt_v2) | Earlier design, development results (Step 3). |
| [`outputs/r4_r5_diagnostics_v1/`](outputs/r4_r5_diagnostics_v1) | Frozen-detector diagnostics (Step 2). |
| [`outputs/report_figures/`](outputs/report_figures) | Every figure used in the report. |

### Data

| Path | Purpose |
|---|---|
| [`Dataset/`](Dataset/README.md) | How to download COCO 2017 and XWOD and rebuild exactly the data we used; classes, splits, streams, dust settings and licences. |
| [`Dataset/COCO/acv-coco6/acv-coco6/`](Dataset/COCO/acv-coco6/acv-coco6) | COCO preparation code (`scripts/`), the dust physics (`dust/`), the evaluator, and the frozen splits and streams. |
| [`Dataset/XWOD/splits/`](Dataset/XWOD/splits) | Our curated XWOD train/valid/test lists. |

---

## Notebook Execution Order

```
Step0_XWOD_Preprocessing   (only to rebuild the data)
        ↓
Step1_Protocol_and_Components  →  Step2_Frozen_Diagnostics  →  Step3_Main_Dev_Experiment  →  Step4_Final_Experiments
        ↓
Step5_DVG_MT_Main_Model    (main results)
```

Steps 1 to 5 read the saved results in `outputs/` and run in seconds (Step 5 in about a minute). They do not train
anything and do not need the data; Step 1 runs two extra sections only if the COCO data is present. In every notebook a
text cell explains each step before its code. To rebuild a notebook from its builder (from `scripts/`):

```powershell
python build_revised_notebooks.py 01 --execute   # also 02, 03, 04
python build_dvgmt_notebook.py                   # Step 5
python build_xwod_notebook.py                    # Step 0 (writes only; does not run it)
```

### Re-running the experiments

Only needed to reproduce the results from scratch; it needs the data (`Dataset/README.md`) and an NVIDIA GPU. The
scripts write to `outputs/` and skip runs that are already complete, so re-run into a copy of the project to keep the
saved results as reported.

| Results | Command (from `scripts/`) |
|---|---|
| Step 2 diagnostics | `python r4_r5_diagnostics.py run`, then `true_ratio`, then `report` |
| Step 3 development runs | `python rtt_v2_experiment.py run`, then `report` |
| Step 4 freeze and held-out runs | `python final_freeze.py`, then `python final_experiment.py run --tiers 1 2 3 4`, then `report` |
| Step 5 DVG-MT | the command list in `outputs/dvg_mt/README.md` |

---

## Setup

Tested on Windows 11 with Python 3.10, an NVIDIA GPU and CUDA 12.8.

1. **Create the environment.**
   ```powershell
   conda create -n adv_cv_project python=3.10
   conda activate adv_cv_project
   ```
2. **Install PyTorch with CUDA** (pick the build for your GPU at [pytorch.org](https://pytorch.org/get-started/locally/); ours):
   ```powershell
   pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
   ```
3. **Install the other packages.**
   ```powershell
   pip install -r requirements.txt
   ```
4. **Install Detectron2** (built from source at commit `247691a1`).
   - Windows: install the Microsoft C++ Build Tools, then run `scripts/setup_detectron2_windows.ps1`. It builds Detectron2
     and registers the `adv_cv_project` Jupyter kernel. It is set for our GPU (`TORCH_CUDA_ARCH_LIST = '12.0'`); change
     that line for a different GPU.
   - Linux / macOS:
     ```bash
     pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git@247691a1c292654867deb35cabb27f18d75a1363"
     python -m ipykernel install --user --name adv_cv_project
     ```
5. **Open the notebooks** with the `adv_cv_project` kernel (Jupyter or VS Code).

The source detector (Detectron2 model zoo, Faster R-CNN R50-FPN 1x, COCO) is downloaded automatically the first time an
experiment needs it; the notebooks do not need it.

---

## Data and Credit

The images are not in this repository. `Dataset/README.md` explains how to download COCO 2017 and XWOD and rebuild exactly
the data we used.

- COCO: T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," ECCV 2014. Annotations CC BY 4.0.
- XWOD: C.-H. Chen, Y.-T. Liu, A. Fadillah, K.-T. Lai, D. Liu, "XWOD: A Real-World Benchmark for Object Detection under
  Extreme Weather Conditions," arXiv:2605.11521, 2026. CC BY-NC-SA 4.0. Our XWOD-derived files (split lists, labels,
  audit records, predictions on XWOD) are shared under the same licence.
- Detectron2: Y. Wu, A. Kirillov, F. Massa, W.-Y. Lo, R. Girshick, Detectron2, 2019.
- Adapters: port of Yoo et al., CVPR 2024.
- Synthetic dust colours: SIRB, Table 5 (Si et al., arXiv:2202.03031). Depth: Depth Anything V2 Small.
