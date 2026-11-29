"""Step 4: checks on the selected real-dust candidate (union teacher 0.6 + density gate t<=0.45 + test-time fusion).

  prepare    contrast cut and random-gate rate matched to the t-gate's gated fraction (unlabelled XWOD images only)
  run        all jobs below (lock dirs; several workers may share the list)
  report     tables + paired bootstrap -> outputs/step4/step4_report.json

Jobs
  retention  the candidate on the FULL XWOD stream (R11 order), 3 seeds; the terminal student is scored on the
             47 clean probe scenes (as in R11). Full-stream AP50 is descriptive (config chosen on these images).
  synthetic  the candidate on the held-out COCO eval streams (clean, mild, moderate, severe), 3 seeds, with
             retention; compared with the R11 runs of the same seeds and streams
  controls   matched controls on the two folds, 3 seeds, pooled over the 265 images:
             ctl_enhance   second view = gray-world + CLAHE instead of physics restoration (teacher union + fusion)
             ctl_contrast  gate on gray-level contrast instead of the estimated transmission (same gated fraction)
             ctl_random    gate a random image subset of the same fraction
"""
import argparse
import gc
import time

import numpy as np

from rd_common import CONFIGS, FINAL, FOLDS, OUT, coco_ap50, gt, main_import, read, save, stream_order
from s1_offline import fuse

S4 = OUT/'step4'
STREAMS = OUT/'step2/streams'
S2RUNS = OUT/'step2/runs'
GATES = CONFIGS/'gate_controls_v1.json'
SEEDS = (2026, 2027, 2028)
COCO = ('eval_clean', 'eval_mild', 'eval_moderate', 'eval_severe')
SEL = dict(teacher='union', threshold=0.6, gate_t=0.45)


def configs():
    g = read(GATES)
    return {'sel': SEL,
            'ctl_enhance': dict(SEL, second_view='enhance'),
            'ctl_contrast': dict(teacher='union', threshold=0.6, gate_score='contrast', gate_cut=g['contrast_cut']),
            'ctl_random': dict(teacher='union', threshold=0.6, gate_score='random', gate_cut=g['gated_fraction']),
            # Step 5 drift control (full stream only)
            'sel_reset64': dict(SEL, reset_every=64), 'sel_reset132': dict(SEL, reset_every=132),
            'sel_ema0.995': dict(SEL, ema=0.995)}


def jobs():
    j = [('sel', 'full', s, True) for s in SEEDS]
    j += [('sel', e, s, True) for e in COCO for s in SEEDS]
    j += [(c, f, s, False) for c in ('ctl_enhance', 'ctl_contrast', 'ctl_random') for f in ('A', 'B') for s in SEEDS]
    return j


def prepare():
    import cv2
    main_import()
    import final_experiment as F
    from rd_engine import contrast_score
    r = F.FinalRunner()
    order = stream_order()
    lines = (FINAL/'xwod_streams/xwod_sand_dust.txt').read_text(encoding='utf-8').splitlines()
    stats = {x['image_id']: x['mean_t'] for x in read(FINAL/'frozen_frontend_channel/xwod_sand_dust/restoration_stats.json')}
    t = np.array([stats[i] for i in order])
    c = np.array([contrast_score(cv2.imread(str(r._resolve(tok)), cv2.IMREAD_COLOR)) for tok in lines])
    frac = float(np.mean(t > SEL['gate_t']))
    cut = float(np.quantile(c, 1 - frac))
    from scipy.stats import spearmanr
    agree = float(np.mean((c > cut) == (t > SEL['gate_t'])))
    out = dict(gated_fraction=frac, contrast_cut=cut, contrast_vs_t_spearman=float(spearmanr(c, t)[0]),
               same_decision_fraction=agree, note='unlabelled XWOD sand/dust images only; no labels used')
    save(GATES, out); print(out)


def run_one(name, stream, seed, retention, root=None):
    root = root or S4
    folder = root/'runs'/name/stream/f'seed{seed}'
    if (folder/'result.json').exists():
        return
    lock = root/'_locks'/f'{name}__{stream}__{seed}'
    try:
        lock.mkdir(parents=True)
    except FileExistsError:
        print(f'skip {name} {stream} {seed}: locked', flush=True); return
    import torch
    main_import()
    import final_experiment as F
    from rd_engine import RDTeacherStudent
    r = F.FinalRunner()
    if stream in ('A', 'B', 'full'):
        ids = r._ids(STREAMS/f'fold{stream}.meta.csv'); batches = r._stream(STREAMS/f'fold{stream}.txt', ids)
        gt_path = STREAMS/f'gt_fold{stream}.json'
    else:
        batches = r.batches(stream); ids = r.ids; gt_path = r.gt_path(stream)
    settings = dict(r.base_settings, seed=seed)
    torch.manual_seed(seed); np.random.seed(seed)
    m = RDTeacherStudent(F.ROOT, settings, r.engine, r.l1, r.l0, configs()[name])
    roles = {'student_input': [], 'student_restored': []}
    segments, snap_seconds = [], [0.]
    if retention and m.rd.get('reset_every'):
        def snapshot():                              # retention of each segment's terminal student, before its reset
            t0 = time.perf_counter(); segments.append(r.score_retention(m.student, m.cfg))
            snap_seconds[0] += time.perf_counter() - t0
        m.on_reset = snapshot
    logs, started = [], time.perf_counter()
    for bid, images in batches:
        out, targets, log = m.adapt_batch(images)
        log['image_ids'] = bid; logs.append(log)
        for role in roles:
            for i, inst in zip(bid, out[role]):
                roles[role].extend(r.to_dets(i, inst))
    seconds = time.perf_counter() - started - snap_seconds[0]
    g = read(gt_path)
    res = dict(config=name, settings=m.rd, stream=stream, seed=seed, images=len(ids), seconds=seconds,
               seconds_per_image=seconds/len(ids), peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,
               optimizer_steps=sum(l['optimizer_steps'] for l in logs), pseudo_labels=sum(l['pseudo_labels'] for l in logs),
               gated_images=sum(l['gated_images'] for l in logs), resets=m.resets,
               ap50=dict(raw=coco_ap50(g, roles['student_input']), restored=coco_ap50(g, roles['student_restored']),
                         tta=coco_ap50(g, fuse([roles['student_input'], roles['student_restored']]))),
               target_labels_used_for_adaptation=False)
    if retention:
        ret = r.score_retention(m.student, m.cfg)
        save(folder/'predictions_retention.json', ret)
        src = read(F.OUT/'source_retention/result.json')['metrics']['mAP50']
        res['retention_ap50'] = 100*r.metrics(F.EVAL_GT/'probe_clean.json', ret)['mAP50']
        res['retention_delta_points'] = res['retention_ap50'] - 100*src
        if segments:
            seg = [100*r.metrics(F.EVAL_GT/'probe_clean.json', d)['mAP50'] - 100*src for d in segments]
            res['segment_retention_delta_points'] = seg
            res['retention_pre_reset_mean'] = float(np.mean(seg)); res['retention_pre_reset_worst'] = float(min(seg))
            save(folder/'predictions_retention_segments.json', segments)
    for role, d in roles.items():
        save(folder/f'predictions_{role}.json', d)
    save(folder/'update_log.json', logs); save(folder/'result.json', res)
    ret_txt = f' ret={res["retention_delta_points"]:+.2f}' if retention else ''
    if segments:
        ret_txt += ' pre-reset=' + ','.join(f'{x:+.2f}' for x in res['segment_retention_delta_points'])
    print(f'RESULT {name:13s} {stream:14s} s{seed} raw={res["ap50"]["raw"]:.2f} tta={res["ap50"]["tta"]:.2f} '
          f'gated={res["gated_images"]}/{len(ids)} steps={res["optimizer_steps"]} resets={m.resets}{ret_txt} {seconds:.0f}s', flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------- report
def _ci(x):
    return f'{x["point"]:+.2f} [{x["ci95"][0]:+.2f}, {x["ci95"][1]:+.2f}]'


def report(B=500):
    main_import()
    import fast_bootstrap as fb
    import final_experiment as F
    rng = np.random.default_rng(2026); rep = {}
    rd = lambda name, stream, seed: S4/'runs'/name/stream/f'seed{seed}'
    def p(folder, ro='raw'):
        raw = read(folder/'predictions_student_input.json')
        return raw if ro == 'raw' else fuse([raw, read(folder/'predictions_student_restored.json')])
    r11 = lambda m, e, s: read(FINAL/m/e/(f'seed{s}' if s else '')/'predictions_student_input.json')

    # --- retention + full stream
    gt_probe = read(F.EVAL_GT/'probe_clean.json'); src = read(F.OUT/'source_retention/predictions.json')
    S11 = read(FINAL/'summary.json')
    rows = []
    for s in SEEDS:
        f = rd('sel', 'full', s); res = read(f/'result.json')
        rows.append(dict(seed=s, ap50_raw=res['ap50']['raw'], ap50_tta=res['ap50']['tta'], retention_delta=res['retention_delta_points'],
                         retention_ci=fb.paired(gt_probe, read(f/'predictions_retention.json'), src, B, rng),
                         seconds_per_image=res['seconds_per_image'], peak_gpu_mib=res['peak_gpu_mib']))
    r11_ret = {}
    for x in S11['retention']:
        if x['experiment'] == 'xwod_sand_dust':
            r11_ret.setdefault(x['method'], []).append(x['point'])
    rep['retention_full_xwod'] = dict(runs=rows, r11_retention_means={k: float(np.mean(v)) for k, v in r11_ret.items()},
                                      r11_seconds_per_image={m: S11['table']['xwod_sand_dust'][m]['seconds_per_image']
                                                             for m in ('generic_ts', 'rtt_channel', 'frozen_raw')})
    print('\nRETENTION / FULL XWOD STREAM (descriptive AP50)')
    for x in rows:
        print(f'  s{x["seed"]} raw={x["ap50_raw"]:.2f} tta={x["ap50_tta"]:.2f} retention {_ci(x["retention_ci"])} '
              f'{x["seconds_per_image"]:.3f}s/img {x["peak_gpu_mib"]:.0f}MiB')
    print('  R11 retention means on XWOD:', {k: round(v, 2) for k, v in rep['retention_full_xwod']['r11_retention_means'].items()})
    print('  R11 s/img:', {k: round(v, 3) for k, v in rep['retention_full_xwod']['r11_seconds_per_image'].items()})

    # --- synthetic
    rep['synthetic'] = {}
    print('\nSYNTHETIC COCO EVAL (92 scenes per level)')
    for e in COCO:
        g = read(F.EVAL_GT/f'{e}.json'); rows = []
        for s in SEEDS:
            f = rd('sel', e, s); res = read(f/'result.json'); a = p(f)
            rows.append(dict(seed=s, raw=res['ap50']['raw'], tta=res['ap50']['tta'], gated=res['gated_images'], images=res['images'],
                             retention_delta=res['retention_delta_points'],
                             vs_generic=fb.paired(g, a, r11('generic_ts', e, s), B, rng),
                             vs_rtt_channel=fb.paired(g, a, r11('rtt_channel', e, s), B, rng),
                             vs_frozen=fb.paired(g, a, r11('frozen_raw', e, None), B, rng)))
        tab = {m: S11['table'][e][m]['student'] for m in ('frozen_raw', 'frozen_frontend_channel', 'generic_ts', 'rtt_channel')}
        rep['synthetic'][e] = dict(runs=rows, r11=tab)
        print(f'  {e}: sel raw={np.mean([x["raw"] for x in rows]):.2f} tta={np.mean([x["tta"] for x in rows]):.2f} '
              f'gated={np.mean([x["gated"] for x in rows]):.0f}/{rows[0]["images"]} ret={np.mean([x["retention_delta"] for x in rows]):+.2f} | '
              + ' '.join(f'{k}={v:.2f}' for k, v in tab.items()))
        for x in rows:
            print(f'     s{x["seed"]} vs generic {_ci(x["vs_generic"])}  vs rtt_channel {_ci(x["vs_rtt_channel"])}  vs frozen {_ci(x["vs_frozen"])}')

    # --- controls, pooled over the two folds (265 images)
    g = gt(); rep['controls'] = {}
    print('\nMATCHED CONTROLS (pooled over folds A+B = 265 images)')
    sel_folder = lambda f, s: S2RUNS/'union0.6_gate0.45'/f'fold{f}'/f'seed{s}'
    for ctl in ('ctl_enhance', 'ctl_contrast', 'ctl_random'):
        rows = []
        for s in SEEDS:
            out = {}
            for ro in ('raw', 'tta'):
                a = [d for f in 'AB' for d in p(sel_folder(f, s), ro)]
                b = [d for f in 'AB' for d in p(rd(ctl, f, s), ro)]
                out[ro] = dict(sel=coco_ap50(g, a), ctl=coco_ap50(g, b), sel_minus_ctl=fb.paired(g, a, b, B, rng))
            out['gated'] = sum(read(rd(ctl, f, s)/'result.json')['gated_images'] for f in 'AB')
            rows.append(dict(seed=s, **out))
        rep['controls'][ctl] = rows
        print(f'  {ctl}: ctl raw={np.mean([x["raw"]["ctl"] for x in rows]):.2f} tta={np.mean([x["tta"]["ctl"] for x in rows]):.2f} '
              f'(sel raw={np.mean([x["raw"]["sel"] for x in rows]):.2f} tta={np.mean([x["tta"]["sel"] for x in rows]):.2f}) '
              f'gated={np.mean([x["gated"] for x in rows]):.0f}/265')
        for x in rows:
            print(f'     s{x["seed"]} sel-ctl raw {_ci(x["raw"]["sel_minus_ctl"])}  tta {_ci(x["tta"]["sel_minus_ctl"])}')
    save(S4/'step4_report.json', rep)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('phase', choices=['prepare', 'run', 'report'])
    a = ap.parse_args()
    if a.phase == 'prepare':
        prepare()
    elif a.phase == 'run':
        for job in jobs():
            run_one(*job)
    else:
        report()


if __name__ == '__main__':
    main()
