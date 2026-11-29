# Datasets

This folder holds the two datasets used in the project. **The images and labels are not in this repository.** COCO and XWOD are large, and their licences ask you to get them from the original source. This README explains how to download them and rebuild exactly the data we used.

You do **not** need any of this to run the notebooks. The result notebooks (Step 1 to Step 5) only read saved results from `outputs/`. You need the data only to re-run the experiments.

| Dataset | Role in the project | Source | Licence |
|---|---|---|---|
| COCO 2017 (val2017 + annotations) | Clean source images; synthetic sand/dust made from them | [cocodataset.org](https://cocodataset.org/#download) | Annotations CC BY 4.0; images under their individual Flickr licences |
| XWOD (sand/dust part) | Real sand/dust test images | Kaggle [`kuantinglai/exwod`](https://www.kaggle.com/datasets/kuantinglai/exwod) | CC BY-NC-SA 4.0 |

## What is in Git and what you must add

```
Dataset/
├── README.md                          ← this file (in Git)
├── COCO/acv-coco6/acv-coco6/
│   ├── scripts/  dust/  configs/  tests/   ← COCO prep code, evaluator and dust physics (in Git)
│   └── data/
│       ├── raw/coco/                  ← YOU ADD: COCO annotations + val2017 (step C1)
│       └── processed/coco6/
│           ├── splits/                ← frozen dev / eval / probe scene lists (in Git)
│           ├── streams/               ← frozen image streams used by every run (in Git)
│           ├── synth_manifest.csv     ← dust parameters + SHA1 of every synthetic image (in Git)
│           ├── report.json            ← image and box counts (in Git)
│           ├── val6_all.json          ← YOU REBUILD (step C2)
│           ├── depth/                 ← YOU REBUILD (step C3)
│           └── synth/                 ← YOU REBUILD (step C4)
└── XWOD/
    ├── splits/                        ← our curated split lists, paths relative to xwod_curated_v1/ (in Git)
    ├── xwod_dataset/xwod_dataset/
    │   ├── export_xwod_by_weather.py, review_xwod.py, xwod_weather_final.csv   ← weather labels (in Git)
    │   └── xwod-dust/                 ← YOU ADD: XWOD dust images + labels (step X2)
    └── xwod_curated_v1/               ← YOU REBUILD (step X4)
```

All code finds the data through these exact paths, relative to the project root. Keep the folder names as shown.

## COCO

Run these from `Dataset/COCO/acv-coco6/acv-coco6/` with the project's Python environment (Detectron2, PyTorch, OpenCV, `transformers`).

**C1. Download COCO 2017 annotations and val2017 (about 1 GB).** On Windows, use Git Bash; the script needs `curl` and `unzip`.
```bash
bash scripts/download_coco.sh
```
This writes `data/raw/coco/annotations/` and `data/raw/coco/val2017/` (5,000 images). The project uses 234 of them, listed in `splits/`. The code looks images up by file name, so the full folder is fine.

**C2. Build the six-class annotation file.** These are the settings recorded in the original file: `min_side` 2.0, no vehicle filter, seed 0.
```bash
python scripts/prepare_coco_subset.py --ann data/raw/coco/annotations/instances_val2017.json --out data/processed/coco6/val6_all.json --split-name val6_all
```

**C3. Compute depth for the dev and eval scenes** (Depth Anything V2 Small, downloaded from Hugging Face; a GPU is recommended).
```bash
python scripts/compute_depth.py --ids data/processed/coco6/splits/dev_ids.txt data/processed/coco6/splits/eval_ids.txt
```

**C4. Render the synthetic dust** (dev and eval × mild, moderate and severe = 561 images). Dust strengths come from `configs/dust_levels.yaml`, and each image's seed is fixed.
```bash
python scripts/synth_dust.py
```

**C5. Check the result.** `synth_dust.py` rewrites `synth_manifest.csv` with the SHA1 of every image it renders. If `git diff data/processed/coco6/synth_manifest.csv` shows no change, your 561 images are byte-identical to ours. The original team confirmed byte-identical re-renders on its own machine. On another machine, a different depth-model revision (ours is `5426e4f0`) or a different OpenCV JPEG encoder can change the bytes slightly.

Do **not** re-run `make_splits.py`, `screen_scenes.py` or `make_streams.py`. The splits came from a manual screening of scenes, and the splits and streams are frozen. These scripts refuse to overwrite the frozen files unless you pass `--force`.

`train6.json` (six-class train2017) and `train_6class.py` were only used for an optional six-class fine-tune. They are not needed for the adaptation experiments.

### The six classes (`configs/class_map.json`)

Every dataset in the project uses the "Project id" column. The 80-class source detector keeps its 80-class head, and `scripts/eval_source.py` maps its predictions to these six classes when scoring.

| Class | COCO id | Project id | Detectron2 80-class index |
|---|---|---|---|
| person | 1 | 1 | 0 |
| car | 3 | 2 | 2 |
| truck | 8 | 3 | 7 |
| bus | 6 | 4 | 5 |
| motorcycle | 4 | 5 | 3 |
| bicycle | 2 | 6 | 1 |

### Splits (clean, manually screened val2017 street scenes)

Images per split, with non-crowd boxes per class:

| Split | Images | person | car | truck | bus | motorcycle | bicycle | Used for |
|---|---|---|---|---|---|---|---|---|
| dev | 95 | 376 | 321 | 58 | 79 | 47 | 25 | Tuning only |
| eval | 92 | 367 | 303 | 63 | 73 | 60 | 31 | Final synthetic results only |
| probe | 47 | 137 | 133 | 26 | 34 | 42 | 13 | Retention checks and the clear phases |

Motorcycle and bicycle have few boxes, so their AP is noisy.

### Streams (`streams/`, batch size 4, seed 2026)

| Stream | Length | Contents |
|---|---|---|
| `streamA_{mild,moderate,severe}` | 92 | Eval scenes at one dust level, in the same order at every level. The model is reset to the source checkpoint before each run |
| `streamA_clean` | 92 | The same scenes without dust (control) |
| `cdc_{mild,moderate,severe}` | 139 | Clear (24 probe) → dust (92 eval) → clear (23 other probe) |
| `probe_retention` | 47 | Scored before and after a Stream A run; never adapted on |

Each `.txt` file is what the adaptation code reads: one image path per line, nothing else. `val2017/<file>` means `data/raw/coco/val2017/<file>`, and `synth/...` means `data/processed/coco6/synth/...`. The `.meta.csv` files (phase and dust level per step) are for the evaluator only.

### Synthetic dust (`dust/`, `configs/dust_levels.yaml`)

- Model, per colour channel c: `I_c = J_c·t_c + A_c·(1 − t_c)`, with `t_c = exp(−β_c·d)`. Boxes are copied unchanged.
- Depth `d`: Depth Anything V2 Small, normalised per image to [0, 1] (near = 0), then `d = 0.25 + 0.75·d` so that near objects also get some dust.
- β: mild 1.5, moderate 3.0, severe 5.0, multiplied by the channel ratios R/G/B = 0.85 / 1.0 / 1.25.
- Dust colour `A`: one of the 21 sand/dust colours in SIRB Table 5 (Si et al., arXiv:2202.03031), with small seeded jitter. This is the standard scattering model with SIRB-derived colours, not SIRB's own synthesis method.
- The same `dust/` code makes the "physically dustier" view used by the adaptation method (re-degradation: `t → t^k`).

### Rules the code follows

Code comments refer to these by number ("rule 3", "rule 6", …). The numbering comes from the original COCO preparation notes, which are now in `archive/`.

1. Never evaluate or tune on train2017; the source checkpoint was trained on it. All dev, eval and probe images come from val2017.
2. Split by scene before making dust, so every dusty copy stays in its scene's split.
3. Adaptation code never sees labels or the true dust parameters (`t`, `A`, `β`). It gets images only; labels go to the evaluator only.
4. The synthetic eval set is frozen once rendered, so every method sees identical pixels.
5. Never modify the original downloads; all processed output goes into `data/processed/`.
6. Images are BGR uint8 in Detectron2/OpenCV and RGB float [0, 1] in the physics code. Convert only with the functions in `dust/colour.py`.
7. The 80-class checkpoint keeps its 80-class head; predictions are mapped to the six classes at evaluation time.

## XWOD

**X1. Download XWOD from Kaggle** (about 3 GB), either with "Download dataset as zip" on the dataset page or with:
```python
import kagglehub
path = kagglehub.dataset_download("kuantinglai/exwod")
```

**X2. Copy the dust images and their YOLO labels** into
`Dataset/XWOD/xwod_dataset/xwod_dataset/xwod-dust/{train,valid,test}/{images,labels}/`.
Our copy has 285 / 130 / 145 images (560 in total), with names such as `dust_test_00002.jpg` and one `.txt` label per image. We have not checked how the current Kaggle archive is organised inside, so compare your counts with these before going on.

**X3. Check the audit evidence.** The curation step reads its human review decisions from `outputs/xwod_audit/` and `configs/xwod_review_overrides.json`. The step stops if the source images differ from the audited version.

**X4. Rebuild the curated dataset.** Run `notebooks/Step0_XWOD_Preprocessing.ipynb` from top to bottom. Its code is in `scripts/xwod_preprocessing.py`, with seed 42 and 400 split trials. It writes `Dataset/XWOD/xwod_curated_v1/`.

**X5. Check the result.** The rebuilt `xwod_curated_v1/splits/*.txt` contain absolute paths. With that prefix removed, they should match the lists in `Dataset/XWOD/splits/`:

| Weather | train | valid | test |
|---|---|---|---|
| sand_dust | 185 | 40 | 40 |
| haze_fog | 84 | 18 | 19 |

The 265 sand/dust images (train + valid + test) are the real-dust test stream used by every experiment. Its frozen order is in `outputs/final_v1/xwod_streams/xwod_sand_dust.txt`. XWOD labels are used only for scoring, never during adaptation.

## Source detector checkpoint

Every experiment starts from the Detectron2 model-zoo Faster R-CNN R50-FPN 1x trained on COCO:
`https://dl.fbaipublicfiles.com/detectron2/COCO-Detection/faster_rcnn_R_50_FPN_1x/137257794/model_final_b275ba.pkl`
(167,266,879 bytes; SHA-256 `b6def88fe428c339d60e718c0e9b4d821580df6a92e02435ef439fea8a3a2395`).
`scripts/coco_project.py` (`checkpoint()`) downloads it on first use into `outputs/coco_readiness/checkpoints/` and records where it came from.

## Credit

If you use these data, cite the original datasets:

- T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," ECCV 2014.
- C.-H. Chen, Y.-T. Liu, A. Fadillah, K.-T. Lai, D. Liu, "XWOD: A Real-World Benchmark for Object Detection under Extreme Weather Conditions," arXiv:2605.11521, 2026.

Our XWOD-derived files (split lists, weather labels, curation decisions) are shared under **CC BY-NC-SA 4.0**, as the XWOD licence requires. We changed the data in these ways: we kept only sand/dust and haze/fog images, corrected known class errors and box overflows, removed confirmed duplicates, and made new grouped splits. The details are in `scripts/xwod_preprocessing.py`. Do not compare scores on our split directly with the original XWOD tables.
