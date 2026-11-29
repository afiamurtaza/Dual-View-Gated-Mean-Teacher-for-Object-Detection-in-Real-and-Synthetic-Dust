# Saved results

Every experiment writes its results here. The notebooks in `notebooks/` only read these files; they never start a run.
The full results folder is about 1.1 GB, so **only the files the notebooks need are in Git (about 20 MB)**: the summaries,
run logs, per-run `result.json` files and a few prediction files. The rest (for example every prediction of every run)
stays on the team's machine. If you re-run an experiment, its script writes the full set again.

| Folder | What it holds | Read by | In Git |
|---|---|---|---|
| `dvg_mt/` | **DVG-MT, our main model**: cross-validation on real dust, long stream, synthetic dust, controls, drift variants. See its `README.md` | Step 5 | `README.md`, every `step*/` report, findings file and log, the oracle `result.json` files, and the per-batch logs and predictions of the DVG-MT and Generic MT test runs (used for the training curves) |
| `final_v1/` | Earlier design (restore-to-teach), final held-out runs on COCO eval and XWOD | Step 4 (and Step 5, for the baselines) | `summary.json`, `freeze_record.json`, `integrity_before.json`, run logs, every `result.json`, the XWOD stream order, the XWOD labels and the Frozen predictions on XWOD |
| `rtt_v2/` | Earlier design, main development experiment (72 runs) | Step 3 (and Step 1, for the plan fingerprint) | `summary.json`, `integrity_before.json`, run and report logs, every `result.json` |
| `r4_r5_diagnostics_v1/` | Frozen-detector diagnostics (views, colour ratios, pseudo-label signals) | Step 2 | `summary.json`, `r5_rows.json`, `*/per_image_estimates.json` |
| `report_figures/` | Every figure used in the report, written by the notebooks and `scripts/s6*.py` | Steps 1–5 | all |
| `xwod_audit/` | Audit of the raw XWOD download (duplicates, label errors, visual review) | Step 0 | the 7 files Step 0 reads: `manifest.json`, `summary.json`, `findings.json`, `visual_evidence.json`, `source_groups.json`, `visual_review.csv`, `all_similarity_candidates_review_status.csv` |
| `xwod_preprocessing_v1/` | Working files of Step 0 | – (written by Step 0) | no; Step 0 rebuilds it |
| `coco_readiness/` | Source checkpoint, COCO development streams, environment records | experiment scripts; Step 1 when the COCO data is present | `dev_streams_v1/` and `checkpoints/source_checkpoint.json`. The checkpoint itself (167 MB) is downloaded automatically, see `Dataset/README.md` |
| `dev_ground_truth/` | Labels of the 63 COCO dev images at each dust level (`*_dev63.json`) and of the 32 clean retention images (`clean_dev_retention32.json`); used only for scoring | `scripts/rtt_v2_experiment.py` (re-runs only) | all 5 files |

The folder names come from the order in which the experiments were run, and the code uses them, so they are kept as they are.
The earlier experiments that led to this design are in `archive/outputs/` (not in Git); see `archive/ARCHIVE_INDEX.md`.

XWOD-derived files (labels, audit records, predictions on XWOD) are shared under CC BY-NC-SA 4.0, as the XWOD licence requires
(see `Dataset/README.md`).
