#!/usr/bin/env python3
"""Training curves from a Detectron2 metrics.json (one JSON object per line).

Plots (1) losses vs iteration (moving average), (2) learning rate, (3) dev AP50 per condition.
Usage: python scripts/plot_curves.py --metrics /kaggle/working/ft6/metrics.json --out curves.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LOSSES = ["total_loss", "loss_cls", "loss_box_reg", "loss_rpn_cls", "loss_rpn_loc"]
CONDS = ["clean", "mild", "moderate", "severe"]


def smooth(y, k=10):
    if len(y) < k:
        return np.asarray(y)
    return np.convolve(y, np.ones(k) / k, mode="valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--baseline", type=float, nargs=4, default=None, metavar=("CLEAN", "MILD", "MOD", "SEV"),
                    help="80-class source AP50 per condition, drawn as dashed lines")
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.metrics.read_text().splitlines() if l.strip()]
    train = [r for r in rows if "total_loss" in r]
    evals = [r for r in rows if "coco6_dev_clean/bbox/AP50" in r]

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    ax = axes[0]
    for k in LOSSES:
        it = [r["iteration"] for r in train if k in r]
        y = [r[k] for r in train if k in r]
        if y:
            ys = smooth(y)
            ax.plot(it[len(it) - len(ys):], ys, label=k, lw=1.5 if k == "total_loss" else 1)
    ax.set(title="Training losses (moving avg)", xlabel="iteration", ylabel="loss")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot([r["iteration"] for r in train if "lr" in r], [r["lr"] for r in train if "lr" in r])
    ax.set(title="Learning rate", xlabel="iteration"); ax.grid(alpha=0.3)

    ax = axes[2]
    colours = dict(zip(CONDS, ["#2b7bba", "#e0a33a", "#c9622b", "#7a3b1d"]))
    for i, c in enumerate(CONDS):
        key = f"coco6_dev_{c}/bbox/AP50"
        pts = [(r["iteration"], r[key] / 100) for r in evals if key in r]
        if pts:
            ax.plot(*zip(*pts), marker="o", color=colours[c], label=f"dev {c}")
        if args.baseline:
            ax.axhline(args.baseline[i], color=colours[c], ls="--", lw=0.8)
    ax.set(title="Dev AP50 (dashed = 80-class source)", xlabel="iteration", ylabel="AP50", ylim=(0, 1))
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print("->", args.out)
    if evals:
        best = max(evals, key=lambda r: r["coco6_dev_clean/bbox/AP50"])
        print("best clean dev AP50 at iter", best["iteration"], ":",
              {c: round(best.get(f"coco6_dev_{c}/bbox/AP50", float("nan")) / 100, 3) for c in CONDS})


if __name__ == "__main__":
    main()
