"""Final held-out experiments, exactly as frozen in configs/final_freeze_v1.json (written by final_freeze.py).
Results shown in notebooks/Step4_Final_Experiments.ipynb.

The engine, views and evaluator are the Step 3 code (rtt_v2_experiment.py), unchanged. This file only adds the held-out streams
(COCO eval, probe retention, clear-dust-clear, XWOD) and the frozen report. The evaluator alone reads labels.
Several workers can share the run list: each run is claimed with an atomic lock directory.

Usage:  python final_experiment.py run --tiers 1 2 3 4
        python final_experiment.py report
"""
from pathlib import Path
import argparse
import csv
import gc
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import rtt_v2_experiment as X  # noqa: E402
from coco_project import save, sha, frozen_inventory, require, same_frozen_data  # noqa: E402
from yoo_reference import make_detector, make_input, state_hash  # noqa: E402
from diagnostics_a1_a3 import pseudo_quality  # noqa: E402
from rtt_v2 import RTTv2, teacher_image, physics_restore  # noqa: E402
import fast_bootstrap as fb  # noqa: E402

read = X.read
FREEZE = ROOT/'configs/final_freeze_v1.json'
OUT = ROOT/'outputs/final_v1'
EVAL_GT = OUT/'evaluator_only'
ADAPTIVE = {'generic_ts': ('raw', 'generic'), 'rtt_enhance': ('enhance', 'generic'),
            'rtt_shared': ('shared', 'generic'), 'rtt_channel': ('channel', 'generic')}
FROZEN = {'frozen_raw': 'raw', 'frozen_frontend_channel': 'channel', 'frozen_frontend_shared': 'shared',
          'frozen_frontend_enhance': 'enhance'}
ALL_FROZEN = list(FROZEN)
# experiment: (tier, adaptive arms, frozen arms, retention readout)
EXPERIMENTS = {
    'xwod_sand_dust': (1, list(ADAPTIVE), ALL_FROZEN, True),
    'eval_moderate': (1, list(ADAPTIVE), ALL_FROZEN, True),
    'eval_severe': (1, list(ADAPTIVE), ALL_FROZEN, True),
    'eval_mild': (2, list(ADAPTIVE), ALL_FROZEN, True),
    'eval_clean': (2, list(ADAPTIVE), ALL_FROZEN, True),
    'xwod_haze_fog': (3, ['generic_ts', 'rtt_channel'], ALL_FROZEN, False),
    'cdc_moderate': (4, ['generic_ts', 'rtt_channel'], ['frozen_raw', 'frozen_frontend_channel'], False),
}


class FinalRunner(X.Runner):
    def __init__(self):
        super().__init__()                      # same engine/settings/evaluator as R6
        self.freeze = read(FREEZE)
        self.streams = self.paths.processed/'streams'
        self.retention_ids = self._ids(self.streams/'probe_retention.meta.csv')
        assert len(self.retention_ids) == 47
        self._gt_cache = {}

    # ---------- data: image paths only reach the model ----------
    @staticmethod
    def _ids(meta):
        with Path(meta).open(newline='', encoding='utf-8') as f:
            return [int(r['image_id']) for r in csv.DictReader(f)]

    def _files(self, exp):
        if exp.startswith('xwod_'):
            return OUT/'xwod_streams'/f'{exp}.txt', OUT/'xwod_streams'/f'{exp}.meta.csv'
        stem = {'cdc_moderate': 'cdc_moderate'}.get(exp, 'streamA_' + exp.replace('eval_', ''))
        return self.streams/f'{stem}.txt', self.streams/f'{stem}.meta.csv'

    def _resolve(self, token):
        rel = Path(token)
        require(not rel.is_absolute() and '..' not in rel.parts, 'Unsafe stream path')
        if token.startswith('val2017/'):
            return self.paths.clean/token[len('val2017/'):]
        if token.startswith('synth/eval/'):
            return self.paths.processed/token
        return self.paths.xwod/token                 # curated XWOD, read in place

    def _stream(self, txt, ids):
        import cv2
        lines = Path(txt).read_text(encoding='utf-8').splitlines()
        assert len(lines) == len(ids)
        for start in range(0, len(lines), 4):
            images = []
            for token in lines[start:start+4]:
                im = cv2.imread(str(self._resolve(token)), cv2.IMREAD_COLOR)
                require(im is not None and im.dtype == np.uint8 and im.ndim == 3, f'cannot read {token}')
                images.append(im)
            yield ids[start:start+len(images)], images

    def batches(self, exp):
        txt, meta = self._files(exp)
        self.ids = self._ids(meta)
        return self._stream(txt, self.ids)

    def retention_batches(self):
        return self._stream(self.streams/'probe_retention.txt', self.retention_ids)

    # ---------- ground truth (evaluator only) ----------
    def gt_path(self, exp):
        if exp != 'cdc_moderate':
            return EVAL_GT/f'{exp}.json'
        target = OUT/'evaluator_derived/cdc_moderate.json'
        if not target.exists():                 # union of the frozen probe-clean and eval-moderate labels
            a, b = read(EVAL_GT/'probe_clean.json'), read(EVAL_GT/'eval_moderate.json')
            ids = set(self._ids(self._files('cdc_moderate')[1]))
            imgs = [im for im in a['images'] + b['images'] if im['id'] in ids]
            anns = [x for x in a['annotations'] + b['annotations'] if x['image_id'] in ids]
            for k, x in enumerate(anns, 1): x['id'] = k
            assert len(imgs) == len(ids) == 139
            save(target, dict(info={}, licenses=[], images=imgs, annotations=anns, categories=b['categories']))
        return target

    def gt_by_image_exp(self, exp):
        out = {i: [] for i in self.ids}
        for a in read(self.gt_path(exp))['annotations']:
            if a['image_id'] in out: out[a['image_id']].append(a)
        return out

    # ---------- runs ----------
    def _locked(self, key, fn):
        lock = OUT/'_locks'/key
        lock.parent.mkdir(parents=True, exist_ok=True)
        try:
            lock.mkdir()
        except FileExistsError:
            print(f'skip {key}: locked by another worker', flush=True); return
        try:
            fn()
        finally:
            lock.rmdir()

    def run_source_retention(self):
        folder = OUT/'source_retention'
        if (folder/'result.json').exists(): return
        def go():
            model, cfg = make_detector(ROOT)
            dets = self.score_retention(model, cfg)
            save(folder/'predictions.json', dets)
            save(folder/'result.json', dict(metrics=self.metrics(EVAL_GT/'probe_clean.json', dets)))
            print(f'RESULT source_retention(probe47) AP50={100*read(folder/"result.json")["metrics"]["mAP50"]:.2f}', flush=True)
            del model; gc.collect(); torch.cuda.empty_cache()
        self._locked('source_retention', go)

    def run_frozen(self, method, exp):
        folder = OUT/method/exp
        if (folder/'result.json').exists(): return
        def go():
            model, cfg = make_detector(ROOT); model.eval()
            view = FROZEN[method]; dets, stats, started = [], [], time.perf_counter()
            for ids, images in self.batches(exp):
                for i, im in zip(ids, images):
                    if view in ('channel', 'shared'):
                        x, maps = physics_restore(im, self.l1, view == 'channel', return_maps=True)
                        stats.append(dict(image_id=i, ratios=[float(v) for v in maps['ratios']], fallback=maps['fallback'],
                                          mean_t=float(maps['t'].mean()), clipped_fraction=float(maps['clipped'].mean())))
                    else:
                        x = teacher_image(view, im, self.l1)
                    with torch.no_grad():
                        inst = model([make_input(x, cfg)[0]])[0]['instances'].to('cpu')
                    dets.extend(self.to_dets(i, inst))
            seconds = time.perf_counter() - started
            save(folder/'predictions_student_input.json', dets)
            if stats: save(folder/'restoration_stats.json', stats)
            res = dict(method=method, experiment=exp, seed=None, view=view, images=len(self.ids),
                       metrics=dict(student_input=self.metrics(self.gt_path(exp), dets)), seconds=seconds,
                       seconds_per_image=seconds/len(self.ids))
            save(folder/'result.json', res)
            print(f'RESULT {method:24s} {exp:15s}       AP50={100*res["metrics"]["student_input"]["mAP50"]:.2f} {seconds:.0f}s', flush=True)
            del model; gc.collect(); torch.cuda.empty_cache()
        self._locked(f'{method}__{exp}', go)

    def run_adaptive(self, method, exp, seed):
        folder = OUT/method/exp/f'seed{seed}'
        if (folder/'result.json').exists(): return
        self._locked(f'{method}__{exp}__{seed}', lambda: self._run_adaptive_final(method, exp, seed, folder))

    def _run_adaptive_final(self, method, exp, seed, folder):
        teacher_view, student_view = ADAPTIVE[method]
        settings = dict(self.base_settings, seed=seed)
        torch.manual_seed(seed); np.random.seed(seed)
        m = RTTv2(ROOT, settings, self.engine, self.l1, self.l0, teacher_view, student_view)
        base_hash = state_hash(m.student, adapters=False)
        roles = {'student_input': [], 'teacher_input': [], 'teacher_view': [], 'student_restored': []}
        pseudo, logs = {}, []
        torch.cuda.reset_peak_memory_stats(); started = time.perf_counter()
        for ids, images in self.batches(exp):
            out, targets, log = m.adapt_batch(images)
            log['image_ids'] = ids; logs.append(log)
            for role, preds in out.items():
                for i, inst in zip(ids, preds): roles[role].extend(self.to_dets(i, inst))
            for i, t in zip(ids, targets): pseudo[i] = t
        seconds = time.perf_counter() - started
        assert state_hash(m.student, adapters=False) == base_hash == state_hash(m.teacher, adapters=False)
        gt = self.gt_path(exp)
        metrics = {role: self.metrics(gt, d) for role, d in roles.items() if d}
        quality = [q for q in pseudo_quality(self, pseudo, self.gt_by_image_exp(exp)) if q['threshold'] == .7][0]
        for role, d in roles.items():
            if d: save(folder/f'predictions_{role}.json', d)
        save(folder/'update_log.json', logs)
        res = dict(method=method, experiment=exp, seed=seed, teacher_view=teacher_view, student_view=student_view,
                   images=len(self.ids), metrics=metrics, optimizer_steps=sum(l['optimizer_steps'] for l in logs),
                   pseudo_labels=sum(l['pseudo_labels'] for l in logs), pseudo_label_quality_at_0_7=quality,
                   seconds=seconds, seconds_per_image=seconds/len(self.ids),
                   peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20, original_weights_unchanged=True,
                   target_labels_used_for_adaptation=False)
        ret_txt = ''
        if EXPERIMENTS[exp][3]:
            retention = self.score_retention(m.student, m.cfg)     # terminal student, no learning
            save(folder/'predictions_retention.json', retention)
            src = read(OUT/'source_retention/result.json')['metrics']['mAP50']
            res['retention'] = self.metrics(EVAL_GT/'probe_clean.json', retention)
            res['retention_delta_points'] = 100*(res['retention']['mAP50'] - src)
            ret_txt = f'ret={res["retention_delta_points"]:+.2f} '
        save(folder/'result.json', res)
        print(f'RESULT {method:24s} {exp:15s} s{seed} student={100*metrics["student_input"]["mAP50"]:.2f} '
              f'teacher={100*metrics["teacher_input"]["mAP50"]:.2f} restored={100*metrics["student_restored"]["mAP50"]:.2f} '
              f'pseudo={res["pseudo_labels"]} R@.7={quality["object_recall_at_iou50"]:.3f} {ret_txt}{seconds:.0f}s', flush=True)
        del m; gc.collect(); torch.cuda.empty_cache()


def run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    r = FinalRunner()
    rec = OUT/'integrity_before.json'
    if not rec.exists():
        save(rec, dict(freeze_sha256=sha(FREEZE), datasets=frozen_inventory(r.paths),
                       code_sha256={n: sha(HERE/n) for n in ('final_experiment.py', 'rtt_v2.py', 'rtt_v2_experiment.py',
                                                             'fast_bootstrap.py')}))
    assert read(rec)['freeze_sha256'] == sha(FREEZE) == read(OUT/'freeze_record.json')['freeze_sha256'], 'Freeze changed!'
    r.run_source_retention()
    seeds = r.freeze['settings']['seeds']
    for tier in sorted(a.tiers):
        exps = [e for e, v in EXPERIMENTS.items() if v[0] == tier]
        for exp in exps:
            for method in EXPERIMENTS[exp][2]:
                r.run_frozen(method, exp)
        for seed in seeds:                          # seed-major inside a tier
            for exp in exps:
                for method in EXPERIMENTS[exp][1]:
                    r.run_adaptive(method, exp, seed)
    before = read(rec)['datasets']
    assert same_frozen_data(before, frozen_inventory(r.paths)), 'Frozen dataset files changed!'
    print('Frozen dataset files unchanged:', sum(map(len, before.values())), flush=True)


# ---------- report (fixed before any final score) ----------
def preds(method, exp, seed, role='student_input'):
    if method.endswith('@restored'):
        method, role = method[:-len('@restored')], 'student_restored'
    sub = f'seed{seed}/' if method in ADAPTIVE else ''
    p = OUT/method/exp/f'{sub}predictions_{role}.json'
    return read(p) if p.exists() else None


def table():
    rows = {}
    for exp in EXPERIMENTS:
        for method in list(FROZEN) + list(ADAPTIVE):
            if method in FROZEN:
                p = OUT/method/exp/'result.json'
                if p.exists():
                    r = read(p)
                    rows.setdefault(exp, {})[method] = dict(student=100*r['metrics']['student_input']['mAP50'],
                                                            student_ap=100*r['metrics']['student_input']['mAP'],
                                                            per_class=r['metrics']['student_input']['per_class'],
                                                            seconds_per_image=r['seconds_per_image'])
                continue
            rs = [read(p) for p in sorted((OUT/method/exp).glob('seed*/result.json'))]
            if not rs: continue
            g = lambda role, key='mAP50': [100*r['metrics'][role][key] for r in rs]
            row = dict(seeds=[r['seed'] for r in rs], student=float(np.mean(g('student_input'))), per_seed_student=g('student_input'),
                       student_ap=float(np.mean(g('student_input', 'mAP'))), teacher=float(np.mean(g('teacher_input'))),
                       student_restored=float(np.mean(g('student_restored'))),
                       teacher_view=float(np.mean(g('teacher_view'))) if 'teacher_view' in rs[0]['metrics'] else None,
                       pseudo_labels=float(np.mean([r['pseudo_labels'] for r in rs])),
                       recall_at_0_7=float(np.mean([r['pseudo_label_quality_at_0_7']['object_recall_at_iou50'] for r in rs])),
                       precision_at_0_7=float(np.mean([r['pseudo_label_quality_at_0_7']['precision_at_iou50'] for r in rs])),
                       optimizer_steps=[r['optimizer_steps'] for r in rs],
                       seconds_per_image=float(np.mean([r['seconds_per_image'] for r in rs])),
                       peak_gpu_mib=float(max(r['peak_gpu_mib'] for r in rs)))
            if 'retention_delta_points' in rs[0]:
                row['retention_delta'] = float(np.mean([r['retention_delta_points'] for r in rs]))
                row['per_seed_retention_delta'] = [r['retention_delta_points'] for r in rs]
            rows.setdefault(exp, {})[method] = row
    return rows


def compare(gt, x, y, exp, seeds, B, rng):
    """Per-seed paired CIs; a frozen-vs-frozen comparison has a single CI."""
    base_x, base_y = x.split('@')[0], y.split('@')[0]
    if base_x in FROZEN and base_y in FROZEN:
        a, b = preds(x, exp, None), preds(y, exp, None)
        return [] if a is None or b is None else [dict(seed=None, **fb.paired(gt, a, b, B, rng))]
    out = []
    for s in seeds:
        a, b = preds(x, exp, s), preds(y, exp, s)
        if a is not None and b is not None:
            out.append(dict(seed=s, **fb.paired(gt, a, b, B, rng)))
    return out


def report(a):
    fz = read(FREEZE); seeds = fz['settings']['seeds']; B = a.resamples
    rng = np.random.default_rng(2026)
    comps = [(x, y, l, True) for x, y, l in fz['confirmatory_comparisons']] + \
            [(x, y, l, False) for x, y, l in fz['secondary_comparisons']]
    gts = {e: read(EVAL_GT/f'{e}.json') for e in EXPERIMENTS if e != 'cdc_moderate'}
    check = {}
    for e in ('eval_moderate', 'xwod_sand_dust'):
        d = preds('rtt_channel', e, seeds[0])
        if d is not None:
            check[e] = fb.check_against_official(gts[e], d, np.random.default_rng(7))
            print(f'fast bootstrap vs official COCOeval ({e}): max |diff| = {check[e]:.2e}', flush=True)
            assert check[e] < 1e-9
    cis = []
    for exp in [e for e in EXPERIMENTS if e != 'cdc_moderate']:
        for x, y, label, confirm in comps:
            for c in compare(gts[exp], x, y, exp, seeds, B, rng):
                cis.append(dict(experiment=exp, comparison=f'{x} - {y}', label=label, confirmatory=confirm, **c))
                print(f'{exp:15s} {x:24s} - {y:24s} s{c["seed"]} {c["point"]:+6.2f} [{c["ci95"][0]:+6.2f}, {c["ci95"][1]:+6.2f}]', flush=True)
    decisions = []
    for x, y, label, confirm in comps:
        comp = f'{x} - {y}'
        sel = [c for c in cis if c['comparison'] == comp]
        d = dict(comparison=comp, label=label, confirmatory=confirm)
        ev = {e: [c for c in sel if c['experiment'] == e] for e in ('eval_moderate', 'eval_severe')}
        if all(ev.values()):
            ss = sorted({c['seed'] for c in sel if c['experiment'] == 'eval_moderate'}, key=lambda s: (s is None, s))
            mean = {e: float(np.mean([c['point'] for c in ev[e]])) for e in ev}
            per_seed = {str(s): any(c['ci95'][0] > 0 for c in sel if c['seed'] == s and c['experiment'] in ev) for s in ss}
            d['coco_eval'] = dict(seed_mean=mean, ci_excludes_0_for_seed=per_seed,
                                  supported=bool(all(v > 0 for v in mean.values()) and all(per_seed.values())),
                                  complete=all(len(v) == len(ss) for v in ev.values()))
        xw = [c for c in sel if c['experiment'] == 'xwod_sand_dust']
        if xw:
            mean = float(np.mean([c['point'] for c in xw]))
            d['xwod_sand_dust'] = dict(seed_mean=mean, per_seed_ci_excludes_0={str(c['seed']): c['ci95'][0] > 0 for c in xw},
                                       supported=bool(mean > 0 and all(c['ci95'][0] > 0 for c in xw)), n=len(xw))
        decisions.append(d)
    # retention on the 47 probe scenes
    gt_r = read(EVAL_GT/'probe_clean.json'); src = read(OUT/'source_retention/predictions.json'); retention = []
    for method in ADAPTIVE:
        for exp, v in EXPERIMENTS.items():
            if not v[3]: continue
            for s in seeds:
                p = OUT/method/exp/f'seed{s}'/'predictions_retention.json'
                if p.exists():
                    res = fb.paired(gt_r, read(p), src, B, rng)
                    retention.append(dict(method=method, experiment=exp, seed=s, **res, guard_0_5_pass=res['point'] >= -0.5))
    # estimator behaviour on real vs synthetic dust
    restoration = {}
    for exp in EXPERIMENTS:
        p = OUT/'frozen_frontend_channel'/exp/'restoration_stats.json'
        if p.exists():
            st = read(p); r = np.array([x['ratios'] for x in st])
            restoration[exp] = dict(images=len(st), mean_ratios_rgb=r.mean(0).tolist(),
                                    blue_above_red=float(np.mean(r[:, 2] > r[:, 0])),
                                    at_bounds=float(np.mean((r <= .7001) | (r >= 1.2999))),
                                    fallback_rate=float(np.mean([x['fallback'] is not None for x in st])),
                                    mean_t=float(np.mean([x['mean_t'] for x in st])),
                                    clipped_fraction=float(np.mean([x['clipped_fraction'] for x in st])))
    # clear-dust-clear: AP50 per phase
    cdc = {}
    pm = ROOT/'Dataset/COCO/acv-coco6/acv-coco6/data/processed/coco6/streams/cdc_moderate.meta.csv'
    if (OUT/'evaluator_derived/cdc_moderate.json').exists():
        with pm.open(newline='', encoding='utf-8') as f: phases = {int(r['image_id']): r['phase'] for r in csv.DictReader(f)}
        full = read(OUT/'evaluator_derived/cdc_moderate.json')
        for phase in ('clear1', 'dust', 'clear2'):
            ids = {i for i, ph in phases.items() if ph == phase}
            sub = dict(full, images=[im for im in full['images'] if im['id'] in ids],
                       annotations=[x for x in full['annotations'] if x['image_id'] in ids])
            for method in EXPERIMENTS['cdc_moderate'][1] + EXPERIMENTS['cdc_moderate'][2]:
                for s in (seeds if method in ADAPTIVE else [None]):
                    d = preds(method, 'cdc_moderate', s)
                    if d is None: continue
                    ap = 100*fb.CachedEval(sub, [x for x in d if x['image_id'] in ids]).ap50()
                    cdc.setdefault(method, {}).setdefault(phase, []).append(ap)
    save(OUT/'summary.json', dict(freeze_sha256=sha(FREEZE), table=table(), bootstrap=cis, decisions=decisions,
                                  retention=retention, restoration_stats=restoration, clear_dust_clear=cdc,
                                  bootstrap_check_max_abs_diff=check))
    for d in decisions:
        print('CONFIRM ' if d['confirmatory'] else 'second. ', d['comparison'],
              {k: (v.get('seed_mean'), v['supported']) for k, v in d.items() if isinstance(v, dict)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['run', 'report'])
    ap.add_argument('--tiers', nargs='+', type=int, default=[1, 2, 3, 4])
    ap.add_argument('--resamples', type=int, default=500)
    a = ap.parse_args()
    run(a) if a.part == 'run' else report(a)


if __name__ == '__main__':
    main()
