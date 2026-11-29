#!/usr/bin/env python3
"""Fine-tune a six-class Faster R-CNN R50-FPN on COCO train6 (Kaggle GPU, Detectron2).

- Init: 6-class slice of the 80-class COCO checkpoint (scripts/make_6class_init.py).
- Train: coco6_train6 (train2017 vehicle scenes), standard Detectron2 augmentation
  (multi-scale ResizeShortestEdge 640-800 + horizontal flip).
- Eval every --eval-period iters on dev: clean + mild/moderate/severe (curves).
- Best checkpoint (model_best.pth) is chosen on CLEAN dev AP50 only: the source model is never tuned on dust.
- Writes OUTPUT_DIR/metrics.json (losses, lr, dev AP) for scripts/plot_curves.py.

Usage
  python scripts/train_6class.py --proj . --train-root /kaggle/input/.../train2017 \
      --clean-root data/raw/coco/val2017 --init /kaggle/working/ckpt/init_6class.pkl --out /kaggle/working/ft6
  # iteration-0 check (no training):  add --eval-only
  # evaluate a trained checkpoint:     --eval-only --init /kaggle/working/ft6/model_best.pth
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

CONFIG = "COCO-Detection/faster_rcnn_R_50_FPN_1x.yaml"
SEVS = ("mild", "moderate", "severe")


def register(proj: Path, train_root: Path, clean_root: Path):
    from detectron2.data.datasets import register_coco_instances

    P = proj / "data/processed/coco6"
    register_coco_instances("coco6_train6", {}, str(P / "train6.json"), str(train_root))
    register_coco_instances("coco6_dev_clean", {}, str(P / "splits/dev.json"), str(clean_root))
    for s in SEVS:
        register_coco_instances(f"coco6_dev_{s}", {}, str(P / f"synth/dev/{s}.json"), str(P / f"synth/dev/{s}"))
    return ("coco6_dev_clean",) + tuple(f"coco6_dev_{s}" for s in SEVS)


def build_cfg(args, test_sets):
    from detectron2 import model_zoo
    from detectron2.config import get_cfg

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(CONFIG))
    cfg.MODEL.WEIGHTS = str(args.init)
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 6
    cfg.DATASETS.TRAIN = ("coco6_train6",)
    cfg.DATASETS.TEST = test_sets
    cfg.DATALOADER.NUM_WORKERS = args.workers
    cfg.SOLVER.IMS_PER_BATCH = args.ims_per_batch
    cfg.SOLVER.BASE_LR = args.lr
    cfg.SOLVER.MAX_ITER = args.max_iter
    cfg.SOLVER.STEPS = (int(args.max_iter * 2 / 3), int(args.max_iter * 11 / 12))
    cfg.SOLVER.WARMUP_ITERS = min(500, args.max_iter // 10)
    cfg.SOLVER.CHECKPOINT_PERIOD = args.eval_period
    cfg.SOLVER.AMP.ENABLED = not args.no_amp
    cfg.TEST.EVAL_PERIOD = args.eval_period
    cfg.SEED = args.seed
    cfg.OUTPUT_DIR = str(args.out)
    assert cfg.INPUT.FORMAT == "BGR"
    return cfg


def make_trainer_cls():
    from detectron2.engine import DefaultTrainer, hooks
    from detectron2.evaluation import COCOEvaluator

    class Trainer(DefaultTrainer):
        @classmethod
        def build_evaluator(cls, cfg, dataset_name, output_folder=None):
            return COCOEvaluator(dataset_name, output_dir=os.path.join(cfg.OUTPUT_DIR, "eval", dataset_name))

        def build_hooks(self):
            hs = super().build_hooks()
            # after EvalHook (second to last), before PeriodicWriter (last)
            hs.insert(len(hs) - 1, hooks.BestCheckpointer(
                self.cfg.TEST.EVAL_PERIOD, self.checkpointer, "coco6_dev_clean/bbox/AP50", "max",
                file_prefix="model_best"))
            return hs

    return Trainer


def summarise(results: dict) -> dict:
    """{dataset: {'bbox': {...}}} -> {dataset: AP50 in [0,1]}"""
    return {k: round(v["bbox"]["AP50"] / 100, 4) for k, v in results.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proj", type=Path, default=Path("."))
    ap.add_argument("--train-root", type=Path, required=True)
    ap.add_argument("--clean-root", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True, help="init_6class.pkl, or a trained .pth with --eval-only")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-iter", type=int, default=6000)
    ap.add_argument("--ims-per-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--eval-period", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--resume", action="store_true", help="resume from the last checkpoint in --out")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.utils.logger import setup_logger

    args.out.mkdir(parents=True, exist_ok=True)
    setup_logger(output=str(args.out / "log.txt"))
    test_sets = register(args.proj, args.train_root, args.clean_root)
    cfg = build_cfg(args, test_sets)
    Trainer = make_trainer_cls()

    if args.eval_only:
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
        res = summarise(Trainer.test(cfg, model))
        tag = Path(cfg.MODEL.WEIGHTS).stem
        (args.out / f"eval_{tag}.json").write_text(json.dumps(res, indent=2))
        print("\nAP50 (dev):", res)
        return

    (args.out / "config.yaml").write_text(cfg.dump())
    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
