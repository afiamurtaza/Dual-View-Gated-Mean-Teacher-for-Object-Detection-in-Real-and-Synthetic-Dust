"""Diagnostics A1-A3 from PHYSICS_REFINEMENT_PROPOSAL.md (evaluator-side; not methods).

A2  Frozen source detector on restored/enhanced dev images (no learning):
    oracle inversion (manifest beta/A + depth recovered from the clean/dusty pair),
    image-only estimates (project Level-1 estimator; colour-compensated DCP),
    generic enhancement (gray-world + CLAHE), and partial restoration (k=0.5).
A3  Pseudo-label precision/recall of those frozen predictions at 0.5-0.8.
A1  Oracle-label adaptation ceiling: the same 16 adapters and 63-scene online
    stream, but ground-truth boxes replace pseudo-labels. Also the same
    'engine' (AdamW, K inner steps) with ordinary pseudo-labels.

Labels and generator parameters are used here ONLY because these are ceilings /
diagnostics. Nothing here is a deployable method. Frozen inputs are read-only;
all outputs go to outputs/diagnostics_a1_a3_v1/.
"""
from pathlib import Path
import argparse
import contextlib
import copy
import csv
import gc
import io
import json
import sys
import time

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from coco_project import ProjectPaths, shared_evaluator, save, sha  # noqa: E402
from yoo_reference import make_detector, make_input, state_hash  # noqa: E402
from teacher_student import (GenericTeacherStudent, METHOD_SETTING_KEYS, select_pseudo_labels,  # noqa: E402
                             update_teacher, student_input)
from physics_teacher_student import estimate_parameters  # noqa: E402
from dust_validation import bgr_to_rgb, rgb_to_bgr  # noqa: E402
from dev_comparison import evaluate_predictions  # noqa: E402

OUT = ROOT/'outputs/diagnostics_a1_a3_v1'
GT_DIR = ROOT/'outputs/dev_ground_truth'
CONDITIONS = ('mild', 'moderate', 'severe')
THRESHOLDS = (0.5, 0.6, 0.7, 0.8)
T_FLOOR = 0.1


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


class Context:
    def __init__(self):
        self.paths = ProjectPaths(ROOT)
        self.evaluator = shared_evaluator(self.paths)
        mapping = read(ROOT/'configs/dataset_class_mapping.json')['classes']
        self.remap = {c['d2_coco80_index']: c['xwod_id'] for c in mapping}
        self.native = {v: k for k, v in self.remap.items()}
        meta = read(self.paths.dev_streams/'meta.json')
        self.ids = meta['adaptation_ids']
        assert len(self.ids) == 63
        self.manifest = {}
        with (self.paths.processed/'synth_manifest.csv').open(newline='') as f:
            for r in csv.DictReader(f):
                if r['split'] == 'dev':
                    self.manifest[(r['severity'], int(r['image_id']))] = r
        self.physics = read(ROOT/'configs/physics_adaptation_v1.json')

    def stream(self, condition):
        with (self.paths.dev_streams/f'streamA_{condition}.meta.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        assert [int(r['image_id']) for r in rows] == self.ids
        return rows

    def gt(self, condition):
        return GT_DIR/f'{condition}_dev63.json'

    def gt_by_image(self, condition):
        data = read(self.gt(condition))
        out = {i: [] for i in self.ids}
        for a in data['annotations']:
            out[a['image_id']].append(a)
        return out

    def dusty(self, row):
        return cv2.imread(str(self.paths.processed/row['path']), cv2.IMREAD_COLOR)

    def clean(self, image_id):
        return cv2.imread(str(self.paths.clean/f'{image_id:012d}.jpg'), cv2.IMREAD_COLOR)


# ----------------------------------------------------------------- restorations (RGB float)

def invert(I, t, A, k, t0=T_FLOOR):
    """t -> t^k on the observed image; k<1 partially restores, k=0 fully inverts."""
    q = np.power(np.maximum(t, t0), k - 1.0)
    return np.clip(I*q + A*(1. - q), 0., 1.)


def oracle_transmission(J, I, beta, A):
    """Evaluator-only: depth d in [0.25,1] recovered per pixel from the clean/dusty pair
    and the manifest beta/A (grid search), then t_c = exp(-beta_c d)."""
    grid = np.linspace(0.25, 1.0, 151, dtype=np.float32)
    best = np.full(I.shape[:2], np.inf, np.float32)
    dmap = np.zeros(I.shape[:2], np.float32)
    for d in grid:
        t = np.exp(-beta*d)
        err = (((J*t + A*(1-t)) - I)**2).sum(axis=2)
        better = err < best
        best[better] = err[better]
        dmap[better] = d
    dmap = cv2.medianBlur(dmap, 5)
    t = np.exp(-beta[None, None, :]*dmap[..., None]).astype(np.float32)
    resid = float(np.sqrt(np.mean((np.clip(J*t + A*(1-t), 0, 1) - I)**2)))
    return t, resid


def box_filter(x, r):
    return cv2.boxFilter(x, -1, (2*r+1, 2*r+1), borderType=cv2.BORDER_REPLICATE)


def guided_filter(guide, src, r=30, eps=1e-3):
    mean_i, mean_p = box_filter(guide, r), box_filter(src, r)
    cov = box_filter(guide*src, r) - mean_i*mean_p
    var = box_filter(guide*guide, r) - mean_i*mean_i
    a = cov/(var + eps)
    b = mean_p - a*mean_i
    return box_filter(a, r)*guide + box_filter(b, r)


def dcp_compensated(I, omega=0.95, patch=15, t0=T_FLOOR):
    """Blue-channel compensation (green-guided) then DCP with I/A normalisation and a
    guided-filter refinement. Returns restored image (k=0), t (HxWx1 broadcast) and A."""
    R, G, B = I[..., 0], I[..., 1], I[..., 2]
    Bc = np.clip(B + (G.mean() - B.mean())*(1 - B)*G, 0, 1)
    comp = np.stack([R, G, Bc], axis=2).astype(np.float32)
    kernel = np.ones((patch, patch), np.uint8)
    dark = cv2.erode(comp.min(axis=2), kernel, borderType=cv2.BORDER_REPLICATE)
    n = max(1, int(dark.size*0.001))
    idx = np.argpartition(dark.ravel(), dark.size - n)[-n:]
    cand = comp.reshape(-1, 3)[idx]
    A = cand[np.argsort(cand.sum(axis=1))[-max(1, n//4):]].mean(axis=0).astype(np.float32)
    A = np.clip(A, 0.1, 1.)
    dark_n = cv2.erode((comp/A).min(axis=2), kernel, borderType=cv2.BORDER_REPLICATE)
    t = np.clip(1 - omega*dark_n, 0.05, 1.).astype(np.float32)
    gray = cv2.cvtColor((comp*255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)/255.
    t = np.clip(guided_filter(gray, t), 0.05, 1.)[..., None].repeat(3, axis=2)
    return comp, t.astype(np.float32), A


def enhance_generic(bgr):
    """Non-physics control: gray-world white balance + CLAHE on L (LAB)."""
    f = bgr.astype(np.float32)
    f *= f.reshape(-1, 3).mean()/np.maximum(f.reshape(-1, 3).mean(axis=0), 1e-6)
    wb = np.clip(f, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(wb, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def views(ctx, condition, row, image_id):
    """All A2 variants for one dusty frame, as BGR uint8. Yields (name, bgr, info)."""
    bgr = ctx.dusty(row)
    I = bgr_to_rgb(bgr)
    yield 'raw', bgr, {}
    m = ctx.manifest[(condition, image_id)]
    beta = np.array([float(m['beta_r']), float(m['beta_g']), float(m['beta_b'])], np.float32)
    A = np.array([float(m['A_r']), float(m['A_g']), float(m['A_b'])], np.float32)
    J = bgr_to_rgb(ctx.clean(image_id))
    assert J.shape == I.shape
    t, resid = oracle_transmission(J, I, beta, A)
    info = dict(oracle_resynthesis_rmse=resid, oracle_t_median=float(np.median(t[..., 1])))
    yield 'oracle_k0', rgb_to_bgr(invert(I, t, A, 0.)), info
    yield 'oracle_k05', rgb_to_bgr(invert(I, t, A, .5)), info
    est = estimate_parameters(bgr, ctx.physics['physics_level1'])
    tl, al = est['transmission_rgb'], est['airlight_rgb']
    info_l1 = dict(A_est=al.tolist(), A_true=A.tolist(), A_abs_err=float(np.abs(al - A).mean()),
                   t_med_est=float(np.median(tl[..., 1])), t_med_true=float(np.median(t[..., 1])))
    yield 'l1est_k0', rgb_to_bgr(invert(I, tl, al, 0.)), info_l1
    yield 'l1est_k05', rgb_to_bgr(invert(I, tl, al, .5)), info_l1
    comp, tc, ac = dcp_compensated(I)
    info_c = dict(A_est=ac.tolist(), A_true=A.tolist(), A_abs_err=float(np.abs(ac - A).mean()),
                  t_med_est=float(np.median(tc[..., 1])), t_med_true=float(np.median(t[..., 1])))
    yield 'dcpcomp_k0', rgb_to_bgr(invert(comp, tc, ac, 0.)), info_c
    yield 'dcpcomp_k05', rgb_to_bgr(invert(comp, tc, ac, .5)), info_c
    yield 'dcpcomp_k0_wb', gray_world(rgb_to_bgr(invert(comp, tc, ac, 0.))), info_c
    yield 'enhance_generic', enhance_generic(bgr), {}


def gray_world(bgr):
    f = bgr.astype(np.float32)
    f *= f.reshape(-1, 3).mean()/np.maximum(f.reshape(-1, 3).mean(axis=0), 1e-6)
    return np.clip(f, 0, 255).astype(np.uint8)


VIEW_NAMES = ('raw', 'oracle_k0', 'oracle_k05', 'l1est_k0', 'l1est_k05',
              'dcpcomp_k0', 'dcpcomp_k05', 'dcpcomp_k0_wb', 'enhance_generic')


# ----------------------------------------------------------------- A3 matching

def iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None)*np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2]-z[:, 0])*(z[:, 3]-z[:, 1])
    return inter/(area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def pseudo_quality(ctx, native_preds, gt_by_image):
    """Class-aware greedy matching at IoU 0.5; matches to crowd regions are ignored."""
    rows = []
    for th in THRESHOLDS:
        tp = fp = ign = targets = usable = 0
        noncrowd = 0
        for image_id in ctx.ids:
            labels = native_preds[image_id]
            keep = labels['scores'] > th
            boxes, classes, scores = labels['boxes'][keep], labels['classes'][keep], labels['scores'][keep]
            targets += len(boxes); usable += int(len(boxes) > 0)
            gts = gt_by_image[image_id]
            noncrowd += sum(not g['iscrowd'] for g in gts)
            for c in np.unique(np.concatenate([classes, [ctx.native[g['category_id']] for g in gts]]).astype(int)):
                pb = boxes[classes == c]; ps = scores[classes == c]
                order = np.argsort(-ps); pb = pb[order]
                g = [x for x in gts if ctx.native[x['category_id']] == c]
                gb = np.array([[x['bbox'][0], x['bbox'][1], x['bbox'][0]+x['bbox'][2], x['bbox'][1]+x['bbox'][3]]
                               for x in g]).reshape(-1, 4)
                crowd = np.array([x['iscrowd'] for x in g], bool)
                ious = iou_matrix(pb, gb); used = np.zeros(len(g), bool)
                for i in range(len(pb)):
                    cand = [j for j in range(len(g)) if not crowd[j] and not used[j] and ious[i, j] >= .5]
                    if cand:
                        used[max(cand, key=lambda j: ious[i, j])] = True; tp += 1
                    elif any(crowd[j] and ious[i, j] >= .5 for j in range(len(g))):
                        ign += 1
                    else:
                        fp += 1
        rows.append(dict(threshold=th, targets=targets, usable_images=usable, true_positive=tp,
                         false_positive=fp, ignored_crowd=ign, noncrowd_gt=noncrowd,
                         precision_at_iou50=tp/max(tp+fp, 1), object_recall_at_iou50=tp/max(noncrowd, 1)))
    return rows


# ----------------------------------------------------------------- A2 + A3 runner

def run_restoration(ctx, conditions, limit=None):
    out = OUT/'a2_a3_restoration'; out.mkdir(parents=True, exist_ok=True)
    model, cfg = make_detector(ROOT); model.eval()
    summary = {}
    for condition in conditions:
        rows = ctx.stream(condition)[:limit] if limit else ctx.stream(condition)
        preds = {v: [] for v in VIEW_NAMES}
        native = {v: {} for v in VIEW_NAMES}
        infos = {v: [] for v in VIEW_NAMES}
        started = time.perf_counter()
        for n, row in enumerate(rows):
            image_id = int(row['image_id'])
            for name, bgr, info in views(ctx, condition, row, image_id):
                with torch.no_grad():
                    inst = model([make_input(bgr, cfg)[0]])[0]['instances'].to('cpu')
                b, s, c = inst.pred_boxes.tensor.numpy(), inst.scores.numpy(), inst.pred_classes.numpy()
                preds[name].extend(ctx.evaluator.remap_detections(image_id, b, s, c, ctx.remap))
                native[name][image_id] = select_pseudo_labels(inst, 0.0, cap=100)
                if info: infos[name].append(dict(image_id=image_id, **info))
                if n < 2:
                    cv2.imwrite(str(out/f'example_{condition}_{image_id}_{name}.jpg'), bgr)
            if (n+1) % 16 == 0:
                print(f'[A2] {condition}: {n+1}/{len(rows)} frames ({time.perf_counter()-started:.0f}s)', flush=True)
        if limit:
            print('[A2] smoke run: skipping metrics'); continue
        gt_by_image = ctx.gt_by_image(condition)
        cond = {}
        for name in VIEW_NAMES:
            metrics = evaluate_predictions(ctx.evaluator, ctx.gt(condition), preds[name])
            quality = pseudo_quality(ctx, native[name], gt_by_image)
            cond[name] = dict(mAP50=metrics['mAP50'], mAP=metrics['mAP'], AP_small=metrics['AP_small'],
                              AR100=metrics['AR100'], per_class={k: v['AP50'] for k, v in metrics['per_class'].items()},
                              pseudo_label_quality=quality, estimate_info=infos[name])
            save(out/condition/f'{name}_predictions.json', preds[name])
            r7 = [q for q in quality if q['threshold'] == .7][0]
            print(f'[A2] {condition:8s} {name:16s} AP50={100*metrics["mAP50"]:6.2f}  AP={100*metrics["mAP"]:6.2f}'
                  f'  P@.7={r7["precision_at_iou50"]:.3f} R@.7={r7["object_recall_at_iou50"]:.3f} n={r7["targets"]}',
                  flush=True)
        summary[condition] = cond
        save(out/'summary.json', summary)
    return summary


# ----------------------------------------------------------------- A1 oracle ceiling

class EngineTeacherStudent(GenericTeacherStudent):
    """Generic loop with optional oracle targets, AdamW and K inner steps (diagnostic)."""

    def __init__(self, root, settings, optimizer='sgd', lr=None, inner_steps=1):
        super().__init__(root, settings)
        self.inner_steps = inner_steps
        if optimizer == 'adamw':
            self.optimizer = torch.optim.AdamW(self.parameters, lr=lr, weight_decay=settings['weight_decay'])
        elif lr is not None:
            for g in self.optimizer.param_groups: g['lr'] = lr

    def predict_student(self, images):
        self.student.eval()
        with torch.no_grad():
            return [self.student([make_input(im, self.cfg)[0]])[0]['instances'].to('cpu') for im in images]

    def adapt(self, images, oracle=None):
        teacher_preds = self.predict(images)          # evaluation predictions: before any update
        student_preds = self.predict_student(images)
        if oracle is None:
            targets = [select_pseudo_labels(p, self.confidence, self.settings['max_pseudo_labels_per_image'],
                                            self.settings['min_box_side']) for p in teacher_preds]
        else:
            targets = oracle
        from detectron2.utils.events import EventStorage
        steps, losses_log = 0, []
        for k in range(self.inner_steps):
            samples = []
            for idx, (im, lab) in enumerate(zip(images, targets)):
                if len(lab['classes']):
                    sample = student_input(im, lab, self.cfg, self.settings['augmentation'], self.rng)[0]
                    if len(sample['instances']): samples.append((idx, sample))
            if not samples: break
            self.optimizer.zero_grad(set_to_none=True); self.student.train()
            total = 0.
            with EventStorage(self.batches_seen):
                for idx, sample in samples:
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        torch.manual_seed(self.settings['seed'] + 1000*self.batches_seen + 100*k + idx)
                        loss = sum(self.student([sample]).values())/len(samples)
                    loss.backward(); total += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(self.parameters, self.settings['gradient_clip_norm'])
            self.optimizer.step(); self.student.eval()
            update_teacher(self.teacher, self.student, self.settings['teacher_ema_decay'])
            steps += 1; losses_log.append(total)
        self.optimizer.zero_grad(set_to_none=True)
        self.batches_seen += 1; self.updates += steps
        return teacher_preds, student_preds, dict(steps=steps, losses=losses_log,
                                                 targets=sum(len(t['classes']) for t in targets))


A1_RUNS = {
    'oracle_sgd_k1':        dict(oracle=True,  optimizer='sgd',   lr=None, inner_steps=1),
    'oracle_adamw3e-4_k4':  dict(oracle=True,  optimizer='adamw', lr=3e-4, inner_steps=4),
    'oracle_adamw1e-3_k4':  dict(oracle=True,  optimizer='adamw', lr=1e-3, inner_steps=4),
    'pseudo_adamw3e-4_k4':  dict(oracle=False, optimizer='adamw', lr=3e-4, inner_steps=4),
    'pseudo_adamw1e-3_k4':  dict(oracle=False, optimizer='adamw', lr=1e-3, inner_steps=4),
}


def oracle_targets(ctx, gt_by_image, image_id):
    g = [a for a in gt_by_image[image_id] if not a['iscrowd']]
    boxes = np.array([[a['bbox'][0], a['bbox'][1], a['bbox'][0]+a['bbox'][2], a['bbox'][1]+a['bbox'][3]]
                      for a in g], np.float32).reshape(-1, 4)
    classes = np.array([ctx.native[a['category_id']] for a in g], np.int64)
    return dict(boxes=boxes, classes=classes, scores=np.ones(len(g), np.float32))


def run_oracle(ctx, conditions, runs, limit=None):
    out = OUT/'a1_oracle'; out.mkdir(parents=True, exist_ok=True)
    generic = read(ROOT/'configs/generic_teacher_student_v1.json')
    settings = {k: generic[k] for k in METHOD_SETTING_KEYS}
    summary_path = out/'summary.json'
    summary = read(summary_path) if summary_path.exists() and not limit else {}
    for condition in conditions:
        rows = ctx.stream(condition)[:limit] if limit else ctx.stream(condition)
        gt_by_image = ctx.gt_by_image(condition)
        for name in runs:
            spec = A1_RUNS[name]
            if not limit and summary.get(condition, {}).get(name):
                print(f'[A1] reuse {condition}/{name}'); continue
            gc.collect(); torch.cuda.empty_cache()
            torch.manual_seed(settings['seed']); np.random.seed(settings['seed'])
            m = EngineTeacherStudent(ROOT, settings, spec['optimizer'], spec['lr'], spec['inner_steps'])
            base_hash = state_hash(m.student, adapters=False)
            init_adapters = {k: v.clone() for k, v in m.initial.items()}
            tp, sp, logs = [], [], []
            started = time.perf_counter()
            for start in range(0, len(rows), 4):
                chunk = rows[start:start+4]
                images = [ctx.dusty(r) for r in chunk]
                ids = [int(r['image_id']) for r in chunk]
                oracle = [oracle_targets(ctx, gt_by_image, i) for i in ids] if spec['oracle'] else None
                t_out, s_out, log = m.adapt(images, oracle)
                logs.append(log)
                for i, a, b in zip(ids, t_out, s_out):
                    tp.extend(ctx.evaluator.remap_detections(i, a.pred_boxes.tensor.numpy(), a.scores.numpy(),
                                                            a.pred_classes.numpy(), ctx.remap))
                    sp.extend(ctx.evaluator.remap_detections(i, b.pred_boxes.tensor.numpy(), b.scores.numpy(),
                                                            b.pred_classes.numpy(), ctx.remap))
            assert state_hash(m.student, adapters=False) == base_hash, 'Original detector weights changed'
            seconds = time.perf_counter() - started
            # Post-stream (transductive, revisits seen images; NOT the online protocol).
            post_t, post_s = [], []
            for start in range(0, len(rows), 4):
                chunk = rows[start:start+4]; images = [ctx.dusty(r) for r in chunk]
                for i, a, b in zip([int(r['image_id']) for r in chunk], m.predict(images), m.predict_student(images)):
                    post_t.extend(ctx.evaluator.remap_detections(i, a.pred_boxes.tensor.numpy(), a.scores.numpy(),
                                                                a.pred_classes.numpy(), ctx.remap))
                    post_s.extend(ctx.evaluator.remap_detections(i, b.pred_boxes.tensor.numpy(), b.scores.numpy(),
                                                                b.pred_classes.numpy(), ctx.remap))
            drift = {}
            for who, model in (('student', m.student), ('teacher', m.teacher)):
                cur = {k: v.detach().cpu() for k, v in model.state_dict().items() if '.acv_adapter.' in k}
                num = sum(float((cur[k]-init_adapters[k]).norm()**2) for k in cur)**.5
                den = sum(float(init_adapters[k].norm()**2) for k in cur)**.5
                drift[who] = num/den
            if limit:
                print(f'[A1] smoke {condition}/{name}: steps={sum(l["steps"] for l in logs)} drift={drift} '
                      f'{seconds:.0f}s', flush=True)
                del m; continue
            ev = lambda d: evaluate_predictions(ctx.evaluator, ctx.gt(condition), d)
            res = dict(spec=spec, optimizer_steps=sum(l['steps'] for l in logs), targets=sum(l['targets'] for l in logs),
                       mean_loss=float(np.mean([x for l in logs for x in l['losses']] or [0])),
                       first_batch_loss=logs[0]['losses'][0] if logs[0]['losses'] else None,
                       last_batch_loss=logs[-1]['losses'][-1] if logs[-1]['losses'] else None,
                       relative_adapter_drift=drift, stream_seconds=seconds)
            for key, d in (('online_teacher', tp), ('online_student', sp), ('post_teacher', post_t), ('post_student', post_s)):
                mm = ev(d); res[key] = dict(mAP50=mm['mAP50'], mAP=mm['mAP'])
            summary.setdefault(condition, {})[name] = res
            save(summary_path, summary)
            save(out/condition/f'{name}_log.json', logs)
            save(out/condition/f'{name}_online_teacher_predictions.json', tp)
            save(out/condition/f'{name}_online_student_predictions.json', sp)
            print(f'[A1] {condition:8s} {name:20s} online T/S AP50={100*res["online_teacher"]["mAP50"]:.2f}/'
                  f'{100*res["online_student"]["mAP50"]:.2f}  post T/S={100*res["post_teacher"]["mAP50"]:.2f}/'
                  f'{100*res["post_student"]["mAP50"]:.2f}  drift S={drift["student"]:.2e} steps={res["optimizer_steps"]}'
                  f'  {seconds:.0f}s', flush=True)
            del m
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['restore', 'oracle'])
    ap.add_argument('--conditions', nargs='+', default=None)
    ap.add_argument('--runs', nargs='+', default=list(A1_RUNS))
    ap.add_argument('--limit', type=int, default=None, help='smoke test on the first N frames')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = Context()
    if a.part == 'restore':
        run_restoration(ctx, a.conditions or list(CONDITIONS), a.limit)
    else:
        run_oracle(ctx, a.conditions or ['moderate', 'severe'], a.runs, a.limit)


if __name__ == '__main__':
    torch.backends.cudnn.benchmark = False
    main()
