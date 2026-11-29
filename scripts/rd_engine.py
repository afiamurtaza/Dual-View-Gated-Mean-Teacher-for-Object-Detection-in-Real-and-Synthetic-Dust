"""Configurable mean-teacher learner for the real-dust study (Step 2).

Subclasses the R6/R11 learner (rtt_v2.RTTv2) without changing it. With the default config it reproduces
Generic MT exactly (raw teacher, threshold 0.7, AdamW 1e-3, K=4, EMA 0.99, generic student view, the same
keyed randomness). The candidate changes are switches:

  teacher    'raw'            raw-image teacher (Generic MT)
             'union'          pseudo-labels from the raw view AND the channel-restored view, merged by class-aware
                              NMS at IoU 0.5 (targets recall, which the oracle says is the limit)
  threshold  pseudo-label confidence (R11: 0.7)
  gate_t     None, or a transmission cut: images whose estimated mean t is above it (light dust) give no
             pseudo-labels, so the student only learns from denser images (Step 1: adaptation hurt light images)
  inner_steps, learning_rate, ema   engine strength (gentler engine on light real dust)

Recorded before any update: student on raw input (primary read-out) and student on the restored input
(used for a test-time raw+restored fusion read-out). No target label is ever used.
"""
import copy

import numpy as np
import torch
from torchvision.ops import batched_nms

from rd_common import main_import

main_import()
import rtt_v2                                                     # noqa: E402
from rtt_v2 import physics_restore, student_view, teacher_image   # noqa: E402
from teacher_student import select_pseudo_labels, student_input, update_teacher  # noqa: E402

DEFAULT = dict(teacher='raw', threshold=0.7, gate_t=None, inner_steps=4, learning_rate=1e-3, ema=0.99,
               second_view='channel', gate_score='t', gate_cut=None, reset_every=None)
# Drift control (Step 5):
#   reset_every N   every N stream images, student and teacher adapters return to the source weights (zero adapters)
#                   and the AdamW state is cleared; only the adapters ever change, so this is a full reset
# Matched controls (Step 4):
#   second_view 'enhance'  the union teacher and the test-time fusion use gray-world + CLAHE instead of the
#                          channel-restored image (same as the R6/R11 enhancement control)
#   gate_score 'contrast'  gate on a non-physical score: gray-level standard deviation; images with contrast above
#                          gate_cut are treated as light (no pseudo-labels). gate_cut is set from the unlabelled
#                          XWOD images so that the gated fraction equals that of the t > 0.45 gate
#   gate_score 'random'    gate each image with probability gate_cut (the same fraction), keyed randomness


def contrast_score(bgr):
    gray = bgr.astype(np.float32).mean(axis=2)/255.
    return float(gray.std())


def merge_union(a, b, cap=100, iou=0.5):
    boxes = np.concatenate([a['boxes'], b['boxes']]); scores = np.concatenate([a['scores'], b['scores']])
    classes = np.concatenate([a['classes'], b['classes']])
    if not len(boxes):
        return a
    keep = batched_nms(torch.as_tensor(boxes), torch.as_tensor(scores), torch.as_tensor(classes), iou).numpy()[:cap]
    return dict(boxes=boxes[keep], classes=classes[keep], scores=scores[keep])


class RDTeacherStudent(rtt_v2.RTTv2):
    def __init__(self, root, settings, engine, l1, l0, config):
        self.rd = dict(DEFAULT, **config)
        engine = copy.deepcopy(engine)
        engine.update(learning_rate=self.rd['learning_rate'], inner_steps_per_batch=self.rd['inner_steps'],
                      teacher_ema_decay=self.rd['ema'], pseudo_label_confidence=self.rd['threshold'])
        settings = dict(settings, teacher_ema_decay=self.rd['ema'], pseudo_label_confidence=self.rd['threshold'])
        super().__init__(root, settings, engine, l1, l0, 'raw', 'generic')
        self._source = {tag: {n: p.detach().clone() for n, p in model.named_parameters() if '.acv_adapter.' in n}
                        for tag, model in (('student', self.student), ('teacher', self.teacher))}
        self.images_seen, self.resets = 0, 0

    def reset_to_source(self):
        with torch.no_grad():
            for tag, model in (('student', self.student), ('teacher', self.teacher)):
                for n, p in model.named_parameters():
                    if n in self._source[tag]:
                        p.copy_(self._source[tag][n])
        self.optimizer = torch.optim.AdamW(self.parameters, lr=self.engine['learning_rate'], weight_decay=self.engine['weight_decay'])
        self.resets += 1

    def adapt_batch(self, images, record_restored=True):
        assert isinstance(images, list) and 0 < len(images) <= 4
        n = self.rd['reset_every']
        if n and self.images_seen and self.images_seen % n == 0:
            if getattr(self, 'on_reset', None):
                self.on_reset()                      # e.g. score clean retention of the segment's terminal student
            self.reset_to_source()
        self.images_seen += len(images)
        pairs = [physics_restore(im, self.l1, True, return_maps=True) for im in images]
        mean_t = [float(p[1]['t'].mean()) for p in pairs]
        if self.rd['second_view'] == 'channel':
            restored = [p[0] for p in pairs]
        else:
            restored = [teacher_image(self.rd['second_view'], im, self.l1) for im in images]
        out = dict(student_input=self._predict(self.student, images),
                   teacher_input=self._predict(self.teacher, images),
                   student_restored=self._predict(self.student, restored))
        th, cap, side = self.rd['threshold'], self.settings['max_pseudo_labels_per_image'], self.settings['min_box_side']
        targets = [select_pseudo_labels(p, th, cap, side) for p in out['teacher_input']]
        if self.rd['teacher'] == 'union':
            out['teacher_view'] = self._predict(self.teacher, restored)
            targets = [merge_union(t, select_pseudo_labels(p, th, cap, side), cap)
                       for t, p in zip(targets, out['teacher_view'])]
        gated = 0
        b = self.batches_seen
        if self.rd['gate_t'] is not None or self.rd['gate_score'] != 't':
            for k, (im, t) in enumerate(zip(images, mean_t)):
                if self.rd['gate_score'] == 't':
                    light = t > self.rd['gate_t']
                elif self.rd['gate_score'] == 'contrast':
                    light = contrast_score(im) > self.rd['gate_cut']
                else:
                    light = self._key(b, 0, k, 9100).random() < self.rd['gate_cut']
                if light:
                    targets[k] = dict(boxes=np.zeros((0, 4), np.float32), classes=np.zeros(0, np.int64),
                                      scores=np.zeros(0, np.float32)); gated += 1
        from detectron2.utils.events import EventStorage
        losses, steps = [], 0
        for k in range(self.inner_steps):
            samples = []
            for idx, (im, lab) in enumerate(zip(images, targets)):
                if not len(lab['classes']):
                    continue
                viewed, _ = student_view(self.student_dust, im, self.l0, self._key(b, k, idx, 8100), self._key(b, k, idx, 8200))
                sample = student_input(viewed, lab, self.cfg, self.settings['augmentation'], self._key(b, k, idx, 3100))[0]
                if len(sample['instances']):
                    samples.append((idx, sample))
            if not samples:
                break
            self.optimizer.zero_grad(set_to_none=True); self.student.train(); total = 0.
            try:
                with EventStorage(b):
                    for idx, sample in samples:
                        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                            torch.manual_seed(self.settings['seed'] + 1000*b + 100*k + idx)
                            loss = sum(self.student([sample]).values())/len(samples)
                        assert torch.isfinite(loss)
                        loss.backward(); total += float(loss.detach())
                torch.nn.utils.clip_grad_norm_(self.parameters, self.settings['gradient_clip_norm'])
                self.optimizer.step()
            finally:
                self.student.eval(); self.optimizer.zero_grad(set_to_none=True)
            update_teacher(self.teacher, self.student, self.settings['teacher_ema_decay'])
            steps += 1; losses.append(total)
        self.batches_seen += 1; self.updates += steps
        log = dict(batch=self.batches_seen, images=len(images), optimizer_steps=steps, losses=losses,
                   pseudo_labels=sum(len(t['classes']) for t in targets), gated_images=gated, mean_t=mean_t)
        return out, targets, log
