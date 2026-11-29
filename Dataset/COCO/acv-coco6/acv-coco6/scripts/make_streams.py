#!/usr/bin/env python3
"""Step 8: ordered stream manifests for the synthetic test-time adaptation experiments.

For every stream two files are written (rule 3: the adaptation code never sees labels or dust parameters):
  streams/<name>.txt          -> ADAPTATION LOADER: one image path per line, in order. Nothing else.
  streams/<name>.meta.csv     -> EVALUATOR ONLY: step, image_id, path, phase, severity, split.

Image paths are relative tokens:
  val2017/<file>                      -> clean COCO val2017 image (resolve against your val2017 root)
  synth/<split>/<severity>/<file>     -> relative to data/processed/coco6/

Streams
  streamA_<sev>          eval scenes at one severity, seeded order. Each run starts from the source model.
  streamA_clean          the same eval scenes clean (reference / no-dust control).
  cdc_<sev>              clear -> dust -> clear: probe scenes (first half) clean, then all eval scenes at <sev>,
                         then probe scenes (second half) clean. No scene repeats within a stream.
  probe_retention        all probe scenes clean. Evaluate before and after a Stream A run; NEVER adapt on it.
                         (Probe scenes do appear in cdc_* clear phases, so for cdc runs recovery is measured on
                         the final clear phase instead.)

Usage
  python scripts/make_streams.py            # refuses to overwrite existing streams unless --force
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco6", type=Path, default=Path("data/processed/coco6"))
    ap.add_argument("--config", type=Path, default=Path("configs/dust_levels.yaml"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--batch-size", type=int, default=4, help="recorded in streams/meta.json; loaders must use it")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    sevs = list(yaml.safe_load(args.config.read_text())["severities"])
    split_dir = args.coco6 / "splits"
    ids = {s: [int(x) for x in (split_dir / f"{s}_ids.txt").read_text().split()] for s in ("eval", "probe")}
    files = {im["id"]: im["file_name"] for im in json.loads((args.coco6 / "val6_all.json").read_text())["images"]}

    out = args.coco6 / "streams"
    if out.exists() and any(out.iterdir()) and not args.force:
        raise SystemExit(f"{out} already has streams (frozen). Use --force only if you mean it.")
    out.mkdir(parents=True, exist_ok=True)

    def order(name, xs):
        xs = sorted(xs)
        random.Random(f"{args.seed}|{name}").shuffle(xs)
        return xs

    def clean(i, split, phase):
        return (i, f"val2017/{files[i]}", phase, "clean", split)

    def dusty(i, split, sev, phase):
        p = f"synth/{split}/{sev}/{files[i]}"
        if not (args.coco6 / p).is_file():
            raise SystemExit(f"missing rendered image {p}; run synth_dust.py first")
        return (i, p, phase, sev, split)

    streams = {}
    ev = order("eval", ids["eval"])  # same scene order across Stream A severities -> paired comparison
    streams["streamA_clean"] = [clean(i, "eval", "clean") for i in ev]
    for s in sevs:
        streams[f"streamA_{s}"] = [dusty(i, "eval", s, "dust") for i in ev]

    pr = order("probe", ids["probe"])
    half = (len(pr) + 1) // 2
    for s in sevs:
        dust_order = order(f"cdc|{s}", ids["eval"])
        streams[f"cdc_{s}"] = ([clean(i, "probe", "clear1") for i in pr[:half]]
                               + [dusty(i, "eval", s, "dust") for i in dust_order]
                               + [clean(i, "probe", "clear2") for i in pr[half:]])
    streams["probe_retention"] = [clean(i, "probe", "retention") for i in sorted(ids["probe"])]

    summary = {}
    for name, rows in streams.items():
        scene_ids = [r[0] for r in rows]
        assert len(scene_ids) == len(set(scene_ids)), f"scene repeats in {name}"
        (out / f"{name}.txt").write_text("".join(f"{r[1]}\n" for r in rows))
        with (out / f"{name}.meta.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "image_id", "path", "phase", "severity", "split"])
            for k, r in enumerate(rows):
                w.writerow([k, *r])
        phases = {}
        for r in rows:
            phases[r[2]] = phases.get(r[2], 0) + 1
        summary[name] = {"length": len(rows), "phases": phases}

    meta = {"seed": args.seed, "batch_size": args.batch_size, "severities": sevs,
            "path_tokens": {"val2017/": "clean COCO val2017 root", "synth/": "relative to data/processed/coco6/"},
            "streams": summary}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    for n, s in summary.items():
        print(f"{n:<18} {s['length']:>4}  {s['phases']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
