"""Step 2-3: candidate fixes for real dust, cross-validated on the two grouped XWOD folds.

  prepare   write fold streams (frozen R11 order) and evaluator-only fold GT under outputs/step2/streams
  smoke     the default config on the FULL stream, seed 2026, to check it reproduces R11 Generic MT (50.22)
  tune      every config in GRID on fold A and on fold B, seed 2026 (lock dirs: several workers may share)
  select    per tuning fold, pick the best (config, read-out) by AP50; frozen 4-view fusion is also a candidate
  test      the selected candidate tuned on fold X is run on the OTHER fold with 3 seeds, next to the default
            (Generic MT on that fold) with the same seeds
  report    paired bootstrap on each test fold, and pooled cross-validated AP50 over all 265 images

Read-outs: 'raw' = student on the raw image (the R11 read-out); 'tta' = box-averaged fusion of the student on the
raw image and on the channel-restored image (test-time fusion, no extra learning).
Every candidate was chosen on labels of the tuning fold only; the test fold is scored once per seed.
"""
import argparse
import gc
import json
import time

import numpy as np

from rd_common import FOLDS, OUT, XWOD_META, coco_ap50, gt, main_import, preds, read, save, stream_order, subset_gt
from s1_offline import fuse

S2 = OUT/'step2'
STREAMS = S2/'streams'
SEEDS = (2026, 2027, 2028)
GRID = {
    'base': {},
    'thr0.6': dict(threshold=0.6),
    'thr0.5': dict(threshold=0.5),
    'union0.7': dict(teacher='union'),
    'union0.6': dict(teacher='union', threshold=0.6),
    'gate0.45': dict(gate_t=0.45),
    'gate0.40': dict(gate_t=0.40),
    'k1': dict(inner_steps=1),
    'k2_lr3e-4': dict(inner_steps=2, learning_rate=3e-4),
    'union0.6_gate0.45': dict(teacher='union', threshold=0.6, gate_t=0.45),
    'thr0.6_k2_lr3e-4': dict(threshold=0.6, inner_steps=2, learning_rate=3e-4),
}
OTHER = {'A': 'B', 'B': 'A'}


def prepare():
    g = gt(); folds = read(FOLDS)['folds']
    lines = (XWOD_META.parent/'xwod_sand_dust.txt').read_text(encoding='utf-8').splitlines()
    order = stream_order(); token = dict(zip(order, lines))
    for f, ids in list(folds.items()) + [('full', order)]:
        STREAMS.mkdir(parents=True, exist_ok=True)
        (STREAMS/f'fold{f}.txt').write_text('\n'.join(token[i] for i in ids) + '\n', encoding='utf-8')
        (STREAMS/f'fold{f}.meta.csv').write_text('step,image_id,path\n' + ''.join(
            f'{n},{i},{token[i]}\n' for n, i in enumerate(ids)), encoding='utf-8')
        save(STREAMS/f'gt_fold{f}.json', subset_gt(g, ids))
    print('streams written:', {f: len(v) for f, v in folds.items()}, 'full', len(order))


def run_one(name, fold, seed):
    folder = S2/'runs'/name/f'fold{fold}'/f'seed{seed}'
    if (folder/'result.json').exists():
        return
    lock = S2/'_locks'/f'{name}__{fold}__{seed}'
    try:
        lock.mkdir(parents=True)
    except FileExistsError:
        print(f'skip {name} {fold} {seed}: locked', flush=True); return
    import torch
    main_import()
    import final_experiment as F
    from rd_engine import RDTeacherStudent
    r = F.FinalRunner()
    ids = r._ids(STREAMS/f'fold{fold}.meta.csv')
    settings = dict(r.base_settings, seed=seed)
    torch.manual_seed(seed); np.random.seed(seed)
    m = RDTeacherStudent(F.ROOT, settings, r.engine, r.l1, r.l0, GRID[name])
    roles = {'student_input': [], 'student_restored': []}
    logs, started = [], time.perf_counter()
    for bid, images in r._stream(STREAMS/f'fold{fold}.txt', ids):
        out, targets, log = m.adapt_batch(images)
        log['image_ids'] = bid; logs.append(log)
        for role in roles:
            for i, inst in zip(bid, out[role]):
                roles[role].extend(r.to_dets(i, inst))
    seconds = time.perf_counter() - started
    g = read(STREAMS/f'gt_fold{fold}.json')
    tta = fuse([roles['student_input'], roles['student_restored']])
    res = dict(config=name, settings=m.rd, fold=fold, seed=seed, images=len(ids), seconds=seconds,
               optimizer_steps=sum(l['optimizer_steps'] for l in logs), pseudo_labels=sum(l['pseudo_labels'] for l in logs),
               gated_images=sum(l['gated_images'] for l in logs),
               ap50=dict(raw=coco_ap50(g, roles['student_input']), restored=coco_ap50(g, roles['student_restored']),
                         tta=coco_ap50(g, tta)),
               target_labels_used_for_adaptation=False)
    for role, d in roles.items():
        save(folder/f'predictions_{role}.json', d)
    save(folder/'update_log.json', logs); save(folder/'result.json', res)
    print(f'RESULT {name:20s} fold{fold} s{seed} raw={res["ap50"]["raw"]:.2f} tta={res["ap50"]["tta"]:.2f} '
          f'restored={res["ap50"]["restored"]:.2f} steps={res["optimizer_steps"]} gated={res["gated_images"]} {seconds:.0f}s', flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()


def frozen_fusion(fold_ids):
    views = [preds(a) for a in ('frozen_raw', 'frozen_frontend_channel', 'frozen_frontend_shared', 'frozen_frontend_enhance')]
    keep = set(fold_ids)
    return fuse([[d for d in v if d['image_id'] in keep] for v in views])


def select():
    folds = read(FOLDS)['folds']; g = gt(); sel = {}
    for f, ids in folds.items():
        cands = {}
        for name in GRID:
            p = S2/'runs'/name/f'fold{f}'/'seed2026'/'result.json'
            if p.exists():
                for ro, v in read(p)['ap50'].items():
                    if ro in ('raw', 'tta'):
                        cands[f'{name}|{ro}'] = v
        cands['frozen|raw'] = coco_ap50(g, preds('frozen_raw'), ids=ids)
        cands['frozen_fusion4|none'] = coco_ap50(g, frozen_fusion(ids), ids=ids)
        best = max(cands, key=cands.get)
        sel[f] = dict(tuned_on=f, tested_on=OTHER[f], best=best, tuning_ap50=cands,
                      missing=[n for n in GRID if f'{n}|raw' not in cands])
        print(f'fold {f}: best {best} = {cands[best]:.2f}')
        for k, v in sorted(cands.items(), key=lambda x: -x[1]):
            print(f'   {k:32s} {v:.2f}')
    save(S2/'selection.json', sel)


def test_plan():
    sel = read(S2/'selection.json'); jobs = []
    for f, s in sel.items():
        name = s['best'].split('|')[0]
        for seed in SEEDS:
            jobs.append(('base', s['tested_on'], seed))
            if name in GRID and name != 'base':
                jobs.append((name, s['tested_on'], seed))
    return list(dict.fromkeys(jobs))


def readout(name, ro, fold, seed, ids):
    if name == 'frozen':
        return [d for d in preds('frozen_raw') if d['image_id'] in set(ids)]
    if name == 'frozen_fusion4':
        return frozen_fusion(ids)
    folder = S2/'runs'/name/f'fold{fold}'/f'seed{seed}'
    raw = read(folder/'predictions_student_input.json')
    return raw if ro == 'raw' else fuse([raw, read(folder/'predictions_student_restored.json')])


def report(B=500):
    main_import()
    import fast_bootstrap as fb
    sel = read(S2/'selection.json'); folds = read(FOLDS)['folds']; g = gt(); rng = np.random.default_rng(2026)
    out = dict(selection={f: s['best'] for f, s in sel.items()}, per_fold={}, pooled={})
    pooled = {}
    for f, s in sel.items():
        t = s['tested_on']; ids = folds[t]; gt_t = read(STREAMS/f'gt_fold{t}.json')
        name, ro = s['best'].split('|')
        rows = []
        for seed in SEEDS:
            best = readout(name, ro, t, seed, ids)
            base = readout('base', 'raw', t, seed, ids)
            frozen = readout('frozen', 'raw', t, seed, ids)
            pooled.setdefault(seed, {}).setdefault('selected', []).extend(best)
            pooled[seed].setdefault('base', []).extend(base)
            pooled[seed].setdefault('frozen', []).extend(frozen)
            # ablation: which part helps, the teacher change (raw read-out) or the test-time fusion (base + tta)?
            sel_raw = readout(name, 'raw', t, seed, ids) if name in GRID else best
            base_tta = readout('base', 'tta', t, seed, ids)
            for k, v in (('selected_raw', sel_raw), ('base_tta', base_tta)):
                pooled[seed].setdefault(k, []).extend(v)
            rows.append(dict(seed=seed, selected=coco_ap50(gt_t, best), base=coco_ap50(gt_t, base), frozen=coco_ap50(gt_t, frozen),
                             selected_raw=coco_ap50(gt_t, sel_raw), base_tta=coco_ap50(gt_t, base_tta),
                             vs_base=fb.paired(gt_t, best, base, B, rng), vs_frozen=fb.paired(gt_t, best, frozen, B, rng),
                             selected_raw_vs_base=fb.paired(gt_t, sel_raw, base, B, rng),
                             vs_base_tta=fb.paired(gt_t, best, base_tta, B, rng)))
        out['per_fold'][f'tuned_{f}_tested_{t}'] = dict(candidate=s['best'], runs=rows)
    for seed, d in pooled.items():
        out['pooled'][seed] = dict({k: coco_ap50(g, v) for k, v in d.items()},
                                   vs_base=fb.paired(g, d['selected'], d['base'], B, rng),
                                   vs_frozen=fb.paired(g, d['selected'], d['frozen'], B, rng),
                                   selected_raw_vs_base=fb.paired(g, d['selected_raw'], d['base'], B, rng),
                                   selected_raw_vs_frozen=fb.paired(g, d['selected_raw'], d['frozen'], B, rng),
                                   vs_base_tta=fb.paired(g, d['selected'], d['base_tta'], B, rng))
    save(S2/'step2_report.json', out)
    print(json.dumps(out['selection']))
    for k, v in out['per_fold'].items():
        print(k, v['candidate'])
        for r in v['runs']:
            print(f'  s{r["seed"]} selected={r["selected"]:.2f} base={r["base"]:.2f} frozen={r["frozen"]:.2f} '
                  f'vs_base={r["vs_base"]["point"]:+.2f} [{r["vs_base"]["ci95"][0]:+.2f},{r["vs_base"]["ci95"][1]:+.2f}] '
                  f'vs_frozen={r["vs_frozen"]["point"]:+.2f} [{r["vs_frozen"]["ci95"][0]:+.2f},{r["vs_frozen"]["ci95"][1]:+.2f}]')
    ci = lambda x: f'{x["point"]:+.2f} [{x["ci95"][0]:+.2f},{x["ci95"][1]:+.2f}]'
    print('pooled cross-validated (265 images)')
    for seed, r in out['pooled'].items():
        print(f'  s{seed} selected={r["selected"]:.2f} selected_raw={r["selected_raw"]:.2f} base={r["base"]:.2f} '
              f'base_tta={r["base_tta"]:.2f} frozen={r["frozen"]:.2f}')
        print(f'      selected-base {ci(r["vs_base"])}  selected-frozen {ci(r["vs_frozen"])}  '
              f'selected-base_tta {ci(r["vs_base_tta"])}  selected_raw-base {ci(r["selected_raw_vs_base"])}  '
              f'selected_raw-frozen {ci(r["selected_raw_vs_frozen"])}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['prepare', 'smoke', 'tune', 'select', 'test', 'report'])
    a = ap.parse_args()
    if a.phase == 'prepare':
        prepare()
    elif a.phase == 'smoke':
        run_one('base', 'full', 2026)
    elif a.phase == 'tune':
        for name in GRID:
            for f in ('A', 'B'):
                run_one(name, f, 2026)
    elif a.phase == 'select':
        select()
    elif a.phase == 'test':
        for job in test_plan():
            run_one(*job)
    else:
        report()


if __name__ == '__main__':
    main()
