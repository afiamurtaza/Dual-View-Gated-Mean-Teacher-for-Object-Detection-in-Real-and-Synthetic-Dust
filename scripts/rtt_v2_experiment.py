"""Declared v2 dev experiment (configs/rtt_v2_protocol.json; results shown in notebooks/Step3_Main_Dev_Experiment.ipynb).

The evaluator alone reads ground truth. Completed records are reused, so an interrupted run resumes
at the next unfinished (method, condition, seed); a partly finished run restarts from source.

Usage:  python rtt_v2_experiment.py run [--conditions ...] [--seeds ...] [--methods ...]
        python rtt_v2_experiment.py report
"""
from pathlib import Path
import argparse
import csv
import gc
import json
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from coco_project import ProjectPaths, shared_evaluator, save, sha, image_only_batches, frozen_inventory, same_frozen_data  # noqa: E402
from yoo_reference import make_detector, make_input, state_hash  # noqa: E402
from teacher_student import METHOD_SETTING_KEYS  # noqa: E402
from dev_comparison import evaluate_predictions  # noqa: E402
from diagnostics_a1_a3 import pseudo_quality  # noqa: E402
from rtt_v2 import RTTv2, teacher_image  # noqa: E402
import fast_bootstrap as fb  # noqa: E402

CONFIG = ROOT/'configs/rtt_v2_protocol.json'
OUT = ROOT/'outputs/rtt_v2'
GT_DIR = ROOT/'outputs/dev_ground_truth'                       # labels of the 63 dev images (evaluator only)
GT_RETENTION = ROOT/'outputs/dev_ground_truth/clean_dev_retention32.json'
ADAPTIVE = {  # method: (teacher view, student view)
    'generic_ts': ('raw', 'generic'), 'rtt_enhance': ('enhance', 'generic'), 'rtt_shared': ('shared', 'generic'),
    'rtt_channel': ('channel', 'generic'), 'rtt_channel_dtl0': ('channel', 'dtl0'), 'rtt_channel_tint': ('channel', 'tint')}
FROZEN = {'frozen_raw': 'raw', 'frozen_frontend_channel': 'channel', 'frozen_frontend_shared': 'shared'}


def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))


class Runner:
    def __init__(self):
        self.cfg = read(CONFIG)
        self.paths = ProjectPaths(ROOT)
        self.evaluator = shared_evaluator(self.paths)
        mapping = read(ROOT/'configs/dataset_class_mapping.json')['classes']
        self.remap = {c['d2_coco80_index']: c['xwod_id'] for c in mapping}
        self.native = {v: k for k, v in self.remap.items()}
        meta = read(self.paths.dev_streams/'meta.json')
        self.ids, self.retention_ids = meta['adaptation_ids'], meta['retention_ids']
        assert len(self.retention_ids) == 32 and not set(self.ids) & set(self.retention_ids)
        generic = read(ROOT/'configs/generic_teacher_student_v1.json')
        self.base_settings = {k: generic[k] for k in METHOD_SETTING_KEYS}
        physics = read(ROOT/'configs/physics_adaptation_v1.json')
        self.l1, self.l0 = physics['physics_level1'], physics['physics_level0']
        e = self.cfg['common_engine']
        self.base_settings.update(teacher_ema_decay=e['teacher_ema_decay'], pseudo_label_confidence=e['pseudo_label_confidence'],
                                  gradient_clip_norm=e['gradient_clip_norm'], weight_decay=e['weight_decay'])
        self.engine = e

    # ---------- data (image-only) ----------
    def _stream(self, stem, expected):
        with (self.paths.dev_streams/f'{stem}.meta.csv').open(newline='') as f:
            assert [int(r['image_id']) for r in csv.DictReader(f)] == expected
        offset = 0
        for batch in image_only_batches(self.paths.dev_streams/f'{stem}.txt', self.paths.clean, self.paths.processed,
                                        self.paths.dev_streams, 4):
            n = len(batch['images'])
            yield expected[offset:offset+n], batch['images']
            offset += n
        assert offset == len(expected)

    def batches(self, condition): return self._stream(f'streamA_{condition}', self.ids)
    def retention_batches(self): return self._stream('probe_retention', self.retention_ids)

    # ---------- evaluator ----------
    def to_dets(self, image_id, inst):
        return self.evaluator.remap_detections(image_id, inst.pred_boxes.tensor.numpy(), inst.scores.numpy(),
                                               inst.pred_classes.numpy(), self.remap)

    def metrics(self, gt_path, dets):
        m = evaluate_predictions(self.evaluator, gt_path, dets)
        return dict(mAP50=m['mAP50'], mAP=m['mAP'], AP_small=m['AP_small'], AR100=m['AR100'],
                    per_class={k: v['AP50'] for k, v in m['per_class'].items()})

    def gt_by_image(self, condition):
        out = {i: [] for i in self.ids}
        for a in read(GT_DIR/f'{condition}_dev63.json')['annotations']: out[a['image_id']].append(a)
        return out

    def score_retention(self, model, cfg):
        model.eval(); dets = []
        with torch.no_grad():
            for ids, images in self.retention_batches():
                for i, im in zip(ids, images):
                    dets.extend(self.to_dets(i, model([make_input(im, cfg)[0]])[0]['instances'].to('cpu')))
        return dets

    # ---------- runs ----------
    def run_source_retention(self):
        folder = OUT/'source_retention'
        if (folder/'result.json').exists(): return
        model, cfg = make_detector(ROOT)
        dets = self.score_retention(model, cfg)
        save(folder/'predictions.json', dets)
        save(folder/'result.json', dict(metrics=self.metrics(GT_RETENTION, dets)))
        print(f'RESULT source_retention AP50={100*read(folder/"result.json")["metrics"]["mAP50"]:.2f}', flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()

    def run_frozen(self, method, condition):
        folder = OUT/method/condition
        if (folder/'result.json').exists(): return
        model, cfg = make_detector(ROOT); model.eval()
        dets, started = [], time.perf_counter()
        for ids, images in self.batches(condition):
            for i, im in zip(ids, images):
                with torch.no_grad():
                    inst = model([make_input(teacher_image(FROZEN[method], im, self.l1), cfg)[0]])[0]['instances'].to('cpu')
                dets.extend(self.to_dets(i, inst))
        save(folder/'predictions_student_input.json', dets)
        res = dict(method=method, condition=condition, seed=None, view=FROZEN[method],
                   metrics=dict(student_input=self.metrics(GT_DIR/f'{condition}_dev63.json', dets)),
                   seconds=time.perf_counter()-started)
        save(folder/'result.json', res)
        print(f'RESULT {method:24s} {condition:8s}       AP50={100*res["metrics"]["student_input"]["mAP50"]:.2f}', flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()

    def run_adaptive(self, method, condition, seed):
        folder = OUT/method/condition/f'seed{seed}'
        if (folder/'result.json').exists(): return
        # Scheduling only: an atomic lock directory lets several workers share the run list without duplicates.
        lock = OUT/'_locks'/f'{method}__{condition}__{seed}'
        lock.parent.mkdir(parents=True, exist_ok=True)
        try:
            lock.mkdir()
        except FileExistsError:
            print(f'skip {method}/{condition}/{seed}: locked by another worker', flush=True); return
        try:
            self._run_adaptive(method, condition, seed, folder)
        finally:
            lock.rmdir()

    def _run_adaptive(self, method, condition, seed, folder):
        teacher_view, student_dust = ADAPTIVE[method]
        settings = dict(self.base_settings, seed=seed)
        torch.manual_seed(seed); np.random.seed(seed)
        m = RTTv2(ROOT, settings, self.engine, self.l1, self.l0, teacher_view, student_dust)
        base_hash = state_hash(m.student, adapters=False)
        roles = {'student_input': [], 'teacher_input': [], 'teacher_view': [], 'student_restored': []}
        pseudo, logs = {}, []
        torch.cuda.reset_peak_memory_stats(); started = time.perf_counter()
        for ids, images in self.batches(condition):
            out, targets, log = m.adapt_batch(images)
            log['image_ids'] = ids; logs.append(log)
            for role, preds in out.items():
                for i, inst in zip(ids, preds): roles[role].extend(self.to_dets(i, inst))
            for i, t in zip(ids, targets): pseudo[i] = t
        seconds = time.perf_counter() - started
        assert state_hash(m.student, adapters=False) == base_hash == state_hash(m.teacher, adapters=False)
        retention = self.score_retention(m.student, m.cfg)          # terminal student, no learning
        gt = GT_DIR/f'{condition}_dev63.json'
        metrics = {role: self.metrics(gt, d) for role, d in roles.items() if d}
        quality = [q for q in pseudo_quality(self, pseudo, self.gt_by_image(condition)) if q['threshold'] == .7][0]
        for role, d in roles.items():
            if d: save(folder/f'predictions_{role}.json', d)
        save(folder/'predictions_retention.json', retention)
        save(folder/'update_log.json', logs)
        src = read(OUT/'source_retention/result.json')['metrics']['mAP50']
        ret = self.metrics(GT_RETENTION, retention)
        res = dict(method=method, condition=condition, seed=seed, teacher_view=teacher_view, student_view=student_dust,
                   metrics=metrics, retention=ret, retention_delta_points=100*(ret['mAP50']-src),
                   optimizer_steps=sum(l['optimizer_steps'] for l in logs), pseudo_labels=sum(l['pseudo_labels'] for l in logs),
                   pseudo_label_quality_at_0_7=quality, seconds=seconds,
                   peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20, original_weights_unchanged=True,
                   target_labels_used_for_adaptation=False)
        save(folder/'result.json', res)
        print(f'RESULT {method:24s} {condition:8s} s{seed} student={100*metrics["student_input"]["mAP50"]:.2f} '
              f'teacher={100*metrics["teacher_input"]["mAP50"]:.2f} restored={100*metrics["student_restored"]["mAP50"]:.2f} '
              f'pseudo={res["pseudo_labels"]} R@.7={quality["object_recall_at_iou50"]:.3f} '
              f'ret={res["retention_delta_points"]:+.2f} {seconds:.0f}s', flush=True)
        del m; gc.collect(); torch.cuda.empty_cache()


def run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    r = Runner()
    if not (OUT/'integrity_before.json').exists():
        save(OUT/'integrity_before.json', dict(config_sha256=sha(CONFIG), datasets=frozen_inventory(r.paths),
                                               code_sha256={n: sha(HERE/n) for n in ('rtt_v2.py', 'rtt_v2_experiment.py')}))
    assert read(OUT/'integrity_before.json')['config_sha256'] == sha(CONFIG), 'Declared protocol changed after runs began'
    r.run_source_retention()
    conditions = a.conditions or r.cfg['conditions']
    seeds = a.seeds or r.cfg['seeds']
    methods = a.methods or list(FROZEN) + list(ADAPTIVE)
    for condition in conditions:
        for method in [m for m in methods if m in FROZEN]:
            r.run_frozen(method, condition)
        for seed in seeds:                       # seed-major: every arm gets seed 2026 first
            for method in [m for m in methods if m in ADAPTIVE]:
                r.run_adaptive(method, condition, seed)
    before = read(OUT/'integrity_before.json')['datasets']
    assert same_frozen_data(before, frozen_inventory(r.paths)), 'Frozen dataset files changed!'
    print('Frozen dataset files unchanged:', sum(map(len, before.values())), flush=True)


# ---------- report ----------
def preds(method, condition, seed, role='student_input'):
    if method.endswith('@restored'):
        method, role = method[:-len('@restored')], 'student_restored'
    sub = f'seed{seed}/' if method in ADAPTIVE else ''
    return read(OUT/method/condition/f'{sub}predictions_{role}.json')


def table(cfg):
    rows = {}
    for c in cfg['conditions']:
        for method in list(FROZEN) + list(ADAPTIVE):
            if method in FROZEN:
                p = OUT/method/c/'result.json'
                if p.exists():
                    rows.setdefault(c, {})[method] = dict(student=100*read(p)['metrics']['student_input']['mAP50'])
                continue
            rs = [read(OUT/method/c/f'seed{s}'/'result.json') for s in cfg['seeds'] if (OUT/method/c/f'seed{s}'/'result.json').exists()]
            if not rs: continue
            g = lambda role, key='mAP50': [100*r['metrics'][role][key] for r in rs]
            rows.setdefault(c, {})[method] = dict(
                seeds=[r['seed'] for r in rs], student=float(np.mean(g('student_input'))), per_seed_student=g('student_input'),
                student_ap=float(np.mean(g('student_input', 'mAP'))), teacher=float(np.mean(g('teacher_input'))),
                student_restored=float(np.mean(g('student_restored'))),
                teacher_view=float(np.mean(g('teacher_view'))) if 'teacher_view' in rs[0]['metrics'] else None,
                pseudo_labels=float(np.mean([r['pseudo_labels'] for r in rs])),
                recall_at_0_7=float(np.mean([r['pseudo_label_quality_at_0_7']['object_recall_at_iou50'] for r in rs])),
                precision_at_0_7=float(np.mean([r['pseudo_label_quality_at_0_7']['precision_at_iou50'] for r in rs])),
                retention_delta=float(np.mean([r['retention_delta_points'] for r in rs])),
                per_seed_retention_delta=[r['retention_delta_points'] for r in rs],
                seconds=float(np.mean([r['seconds'] for r in rs])), peak_gpu_mib=float(max(r['peak_gpu_mib'] for r in rs)))
    return rows


def decide(cis, comparison, seeds):
    sel = {(c['condition'], c['seed']): c for c in cis if c['comparison'] == comparison}
    mean = {cond: float(np.mean([sel[(cond, s)]['point'] for s in seeds])) for cond in ('moderate', 'severe')}
    per_seed = {s: any(sel[(cond, s)]['ci95'][0] > 0 for cond in ('moderate', 'severe')) for s in seeds}
    return dict(comparison=comparison, seed_mean=mean, ci_excludes_0_for_seed=per_seed,
                supported=bool(all(v > 0 for v in mean.values()) and all(per_seed.values())))


def report(a):
    cfg = read(CONFIG); seeds = cfg['seeds']; B = a.resamples
    rng = np.random.default_rng(2026)
    gt = {c: read(GT_DIR/f'{c}_dev63.json') for c in ('moderate', 'severe')}
    check = fb.check_against_official(gt['moderate'], preds('rtt_channel', 'moderate', seeds[0]), np.random.default_rng(7))
    print(f'fast bootstrap vs official COCOeval: max |diff| = {check:.2e}', flush=True)
    assert check < 1e-9
    comps = cfg['primary_comparisons'] + cfg['secondary_comparisons']
    cis = []
    for cond in ('moderate', 'severe'):
        for x, y, label in comps:
            for s in seeds:
                res = fb.paired(gt[cond], preds(x, cond, s), preds(y, cond, s), B, rng)
                cis.append(dict(condition=cond, comparison=f'{x} - {y}', label=label, seed=s, **res))
                print(f'{cond:8s} {x:24s} - {y:24s} s{s} {res["point"]:+6.2f} [{res["ci95"][0]:+6.2f}, {res["ci95"][1]:+6.2f}]', flush=True)
    decisions = [dict(decide(cis, f'{x} - {y}', seeds), label=label, primary=[x, y, label] in cfg['primary_comparisons'])
                 for x, y, label in comps]
    gt_r = read(GT_RETENTION); retention = []
    src = read(OUT/'source_retention/predictions.json')
    for method in ADAPTIVE:
        for c in cfg['conditions']:
            for s in seeds:
                res = fb.paired(gt_r, read(OUT/method/c/f'seed{s}'/'predictions_retention.json'), src, B, rng)
                retention.append(dict(method=method, condition=c, seed=s, **res, guard_0_5_pass=res['point'] >= -0.5))
    save(OUT/'summary.json', dict(table=table(cfg), bootstrap=cis, decisions=decisions, retention=retention,
                                  bootstrap_check_max_abs_diff=check))
    for d in decisions:
        print(('PRIMARY  ' if d['primary'] else 'secondary'), d['comparison'], d['seed_mean'], 'SUPPORTED' if d['supported'] else 'not supported')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['run', 'report'])
    ap.add_argument('--conditions', nargs='+')
    ap.add_argument('--seeds', nargs='+', type=int)
    ap.add_argument('--methods', nargs='+')
    ap.add_argument('--resamples', type=int, default=500)
    a = ap.parse_args()
    run(a) if a.part == 'run' else report(a)


if __name__ == '__main__':
    main()
