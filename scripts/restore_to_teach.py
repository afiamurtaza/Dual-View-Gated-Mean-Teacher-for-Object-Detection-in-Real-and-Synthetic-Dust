"""Restore-to-teach (RTT): physics restoration feeds the TEACHER, the student learns on raw dust.

Image-only: the restoration uses the project's Level-1 estimator on the incoming
image (no labels, generator parameters, severity or phase). The common engine is
AdamW + K inner steps (configs/restore_to_teach_v1.json); the 16 adapters, generic
student augmentation, pseudo-label rule and EMA teacher are inherited unchanged.
"""
import copy
import numpy as np
import torch
import cv2

from teacher_student import GenericTeacherStudent, select_pseudo_labels, update_teacher, student_input
from yoo_reference import make_input
from physics_teacher_student import estimate_parameters
from dust_validation import bgr_to_rgb, rgb_to_bgr

VIEWS = ('raw', 'physics', 'enhance')


def physics_restore(bgr, physics_settings, t_floor=0.1):
    """Full inversion of I = J t + A (1 - t) with the image-only Level-1 estimate."""
    est = estimate_parameters(bgr, physics_settings)
    t, a = est['transmission_rgb'], est['airlight_rgb']
    rgb = bgr_to_rgb(bgr)
    restored = np.clip((rgb - a)/np.maximum(t, t_floor) + a, 0., 1.)
    return rgb_to_bgr(restored), dict(airlight=a.tolist(), t_median=float(np.median(t)),
                                      fallback=est['fallback_reason'])


def enhance_generic(bgr):
    """Non-physics control: gray-world white balance + CLAHE on L (LAB)."""
    f = bgr.astype(np.float32)
    f *= f.reshape(-1, 3).mean()/np.maximum(f.reshape(-1, 3).mean(axis=0), 1e-6)
    wb = np.clip(f, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(wb, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def make_view(name, bgr, physics_settings):
    if name == 'raw':
        return bgr
    if name == 'physics':
        return physics_restore(bgr, physics_settings)[0]
    if name == 'enhance':
        return enhance_generic(bgr)
    raise ValueError(name)


class RestoreToTeach(GenericTeacherStudent):
    checkpoint_schema = 'restore-to-teach-v1'

    def __init__(self, root, settings, engine, physics_settings, teacher_view='raw', input_view='raw'):
        assert teacher_view in VIEWS and input_view in VIEWS
        super().__init__(root, settings)
        self.engine = copy.deepcopy(engine)
        self.physics_settings = copy.deepcopy(physics_settings)
        self.teacher_view, self.input_view = teacher_view, input_view
        assert engine['optimizer'] == 'AdamW'
        self.optimizer = torch.optim.AdamW(self.parameters, lr=engine['learning_rate'],
                                           weight_decay=engine['weight_decay'])
        self.inner_steps = int(engine['inner_steps_per_batch'])
        assert self.settings['teacher_ema_decay'] == engine['teacher_ema_decay']
        assert self.settings['pseudo_label_confidence'] == engine['pseudo_label_confidence']

    def _predict(self, model, images):
        model.eval()
        with torch.no_grad():
            return [model([make_input(im, self.cfg)[0]])[0]['instances'].to('cpu') for im in images]

    def adapt_batch(self, images):
        assert isinstance(images, list) and 0 < len(images) <= 4
        assert all(isinstance(im, np.ndarray) and im.dtype == np.uint8 and im.ndim == 3 for im in images)
        inputs = [make_view(self.input_view, im, self.physics_settings) for im in images]
        # All recorded predictions happen before any update that uses this batch.
        out = dict(teacher_input=self._predict(self.teacher, inputs),
                   student_input=self._predict(self.student, inputs))
        if self.teacher_view != self.input_view:
            teacher_images = [make_view(self.teacher_view, im, self.physics_settings) for im in images]
            out['teacher_view'] = self._predict(self.teacher, teacher_images)
            source = out['teacher_view']
        else:
            source = out['teacher_input']
        targets = [select_pseudo_labels(p, self.confidence, self.settings['max_pseudo_labels_per_image'],
                                        self.settings['min_box_side']) for p in source]
        from detectron2.utils.events import EventStorage
        losses, steps = [], 0
        for k in range(self.inner_steps):
            samples = []
            for idx, (im, lab) in enumerate(zip(inputs, targets)):
                if len(lab['classes']):
                    sample = student_input(im, lab, self.cfg, self.settings['augmentation'], self.rng)[0]
                    if len(sample['instances']):
                        samples.append((idx, sample))
            if not samples:
                break
            self.optimizer.zero_grad(set_to_none=True)
            self.student.train()
            total = 0.
            try:
                with EventStorage(self.batches_seen):
                    for idx, sample in samples:
                        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                            torch.manual_seed(self.settings['seed'] + 1000*self.batches_seen + 100*k + idx)
                            loss = sum(self.student([sample]).values())/len(samples)
                        assert torch.isfinite(loss)
                        loss.backward()
                        total += float(loss.detach())
                torch.nn.utils.clip_grad_norm_(self.parameters, self.settings['gradient_clip_norm'])
                self.optimizer.step()
            finally:
                self.student.eval()
                self.optimizer.zero_grad(set_to_none=True)
            update_teacher(self.teacher, self.student, self.settings['teacher_ema_decay'])
            steps += 1
            losses.append(total)
        self.batches_seen += 1
        self.updates += steps
        log = dict(batch=self.batches_seen, images=len(images), optimizer_steps=steps, losses=losses,
                   pseudo_labels=sum(len(t['classes']) for t in targets),
                   pseudo_labels_per_image=[len(t['classes']) for t in targets])
        return out, targets, log
