"""Step 5: does a periodic reset (or a slower teacher) fix the drift of the candidate on one long real-dust stream?

Step 4 found the candidate gains less on the full 265-image XWOD stream than on the two half-length folds, and loses
more on clean images (retention -4.3). Variants, all on the full stream in R11 order, 3 seeds, with retention:
  sel_reset64    reset student + teacher adapters and AdamW to the source every 64 images
  sel_reset132   every 132 images (one reset; mimics the two fold-length streams)
  sel_ema0.995   no reset; teacher EMA 0.995 instead of 0.99
Compared with the no-reset candidate (Step 4 runs), R11 Generic MT and Frozen. Descriptive: chosen after seeing the
full-stream result, so a gain here is a hypothesis for a fresh dataset, not a confirmed result.
Usage: python s5_reset.py run   |   python s5_reset.py report
"""
import argparse

import numpy as np

from rd_common import OUT, SEEDS, gt, main_import, preds, read, save
from s1_offline import fuse
from s4_checks import run_one

S5 = OUT/'step5'
S4 = OUT/'step4'
VARIANTS = ('sel_reset64', 'sel_reset132', 'sel_ema0.995')


def report(B=500):
    main_import()
    import fast_bootstrap as fb
    import final_experiment as F
    g = gt(); rng = np.random.default_rng(2026)
    gt_probe = read(F.EVAL_GT/'probe_clean.json'); src = read(F.OUT/'source_retention/predictions.json')
    fr = preds('frozen_raw'); rep = {}
    arms = {'sel (no reset)': S4/'runs/sel/full', **{v: S5/'runs'/v/'full' for v in VARIANTS}}
    base = {}                                     # no-reset predictions per seed, for the direct variant - no-reset contrast
    for name, root in arms.items():
        rows = []
        for s in SEEDS:
            f = root/f'seed{s}'; res = read(f/'result.json')
            raw = read(f/'predictions_student_input.json'); tta = fuse([raw, read(f/'predictions_student_restored.json')])
            ge = preds('generic_ts', s)
            row = dict(seed=s, raw=res['ap50']['raw'], tta=res['ap50']['tta'], retention=res['retention_delta_points'],
                       resets=res.get('resets', 0),
                       retention_pre_reset=res.get('segment_retention_delta_points'),
                       retention_pre_reset_mean=res.get('retention_pre_reset_mean'),
                       tta_vs_generic=fb.paired(g, tta, ge, B, rng), tta_vs_frozen=fb.paired(g, tta, fr, B, rng),
                       raw_vs_generic=fb.paired(g, raw, ge, B, rng),
                       retention_ci=fb.paired(gt_probe, read(f/'predictions_retention.json'), src, B, rng))
            if name == 'sel (no reset)':
                base[s] = (raw, tta)
            else:
                row['raw_vs_no_reset'] = fb.paired(g, raw, base[s][0], B, rng)
                row['tta_vs_no_reset'] = fb.paired(g, tta, base[s][1], B, rng)
            rows.append(row)
        rep[name] = rows
        m = lambda k: np.mean([r[k] for r in rows])
        ci = lambda r, k: f'{r[k]["point"]:+.2f} [{r[k]["ci95"][0]:+.2f},{r[k]["ci95"][1]:+.2f}]'
        print(f'{name:16s} raw={m("raw"):.2f} tta={m("tta"):.2f} retention={m("retention"):+.2f} resets={rows[0]["resets"]}')
        for r in rows:
            print(f'    s{r["seed"]} tta-generic {ci(r, "tta_vs_generic")}  tta-frozen {ci(r, "tta_vs_frozen")}  '
                  f'raw-generic {ci(r, "raw_vs_generic")}  retention {ci(r, "retention_ci")}'
                  + (f'  raw-noreset {ci(r, "raw_vs_no_reset")}  tta-noreset {ci(r, "tta_vs_no_reset")}'
                     + (f'  pre-reset mean {r["retention_pre_reset_mean"]:+.2f}' if r['retention_pre_reset_mean'] is not None else '')
                     if 'tta_vs_no_reset' in r else ''))
    save(S5/'step5_report.json', rep)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('phase', choices=['run', 'report'])
    a = ap.parse_args()
    if a.phase == 'run':
        for v in VARIANTS:
            for s in SEEDS:
                run_one(v, 'full', s, True, root=S5)
    else:
        report()


if __name__ == '__main__':
    main()
