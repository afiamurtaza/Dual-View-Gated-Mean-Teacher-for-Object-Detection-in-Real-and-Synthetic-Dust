"""Restore-to-teach v2 components (configs/rtt_v2_protocol.json; explained in notebooks/Step1_Protocol_and_Components.ipynb).

Image-only throughout: no labels, generator parameters, severity or phase enter adaptation.

* physics_restore(..., channel_dependent=True|False): channel-dependent Level-1 restoration, or the
  shared-transmission control with the same tau(x), airlight, smoothing and floors (r_c = 1).
* enhance_generic: non-physical gray-world + CLAHE control (unchanged from v1).
* student_view(...): generic / Level-0 dust / matched-strength tint, composed BEFORE generic augmentation.
* RTTv2: AdamW + K inner steps mean teacher; keyed randomness; predictions recorded before updates.
"""
import copy
import numpy as np
import torch
import cv2

from teacher_student import GenericTeacherStudent, select_pseudo_labels, update_teacher, student_input
from yoo_reference import make_input
from physics_teacher_student import estimate_parameters, make_physics_view, validate_settings
from dust_validation import bgr_to_rgb, rgb_to_bgr
from restore_to_teach import enhance_generic

TEACHER_VIEWS = ('raw', 'channel', 'shared', 'enhance')
STUDENT_VIEWS = ('generic', 'dtl0', 'tint')
RESTORE_FLOOR = 0.1


def transmission(bgr, settings, channel_dependent=True):
    """Return (t_rgb, airlight, estimate). Shared mode keeps tau(x) and sets r_c = 1."""
    est = estimate_parameters(bgr, settings)
    t, ratios = est['transmission_rgb'], est['attenuation_rgb_relative']
    if not channel_dependent:
        tau = -np.log(t[..., 1]) / float(ratios[1])          # t_c = exp(-r_c tau)  ->  tau
        t = np.repeat(np.exp(-tau)[..., None], 3, axis=2).astype(np.float32)
    return t, est['airlight_rgb'], est


def physics_restore(bgr, settings, channel_dependent=True, t_floor=RESTORE_FLOOR, return_maps=False):
    t, a, est = transmission(bgr, settings, channel_dependent)
    rgb = bgr_to_rgb(bgr)
    unclipped = (rgb - a) / np.maximum(t, t_floor) + a
    restored = np.clip(unclipped, 0., 1.)
    out = rgb_to_bgr(restored)
    if return_maps:
        clipped = np.any((unclipped < 0.) | (unclipped > 1.), axis=2)
        return out, dict(t=t, airlight=a, ratios=est['attenuation_rgb_relative'], clipped=clipped,
                         fallback=est['fallback_reason'])
    return out


def teacher_image(name, bgr, settings):
    if name == 'raw':
        return bgr
    if name == 'channel':
        return physics_restore(bgr, settings, True)
    if name == 'shared':
        return physics_restore(bgr, settings, False)
    if name == 'enhance':
        return enhance_generic(bgr)
    raise ValueError(name)


def tint_view(bgr, rng, l0_settings, l0_rng):
    """Matched-strength non-physical tint: Level 0's per-image blend weight, random colour."""
    _, _, details = make_physics_view(bgr, l0_rng, l0_settings)
    weight = float(details['added_blend_max'])
    colour = rng.uniform(0.2, 0.9, size=3).astype(np.float32)
    rgb = bgr_to_rgb(bgr)
    distance = float(np.max(np.abs(rgb - colour)))
    weight = min(weight, l0_settings['max_rgb_change'] / max(distance, 1e-12), l0_settings['max_added_blend'])
    out = np.clip(rgb * (1 - weight) + colour * weight, 0., 1.)
    return rgb_to_bgr(out), dict(weight=weight, colour=colour.tolist(), l0_weight=float(details['added_blend_max']))


def student_view(name, bgr, l0_settings, dust_rng, colour_rng):
    """dust_rng drives Level 0's strength draw identically for dtl0 and tint; colour_rng only the tint colour."""
    if name == 'generic':
        return bgr, None
    if name == 'dtl0':
        view, _, details = make_physics_view(bgr, dust_rng, l0_settings)
        return view, dict(weight=float(details['added_blend_max']))
    if name == 'tint':
        return tint_view(bgr, colour_rng, l0_settings, dust_rng)
    raise ValueError(name)


class RTTv2(GenericTeacherStudent):
    checkpoint_schema = 'rtt-v2'

    def __init__(self, root, settings, engine, l1_settings, l0_settings, teacher_view='raw', student_dust='generic'):
        assert teacher_view in TEACHER_VIEWS and student_dust in STUDENT_VIEWS
        super().__init__(root, settings)
        self.engine = copy.deepcopy(engine)
        self.l1 = validate_settings(copy.deepcopy(l1_settings))
        self.l0 = validate_settings(copy.deepcopy(l0_settings))
        self.teacher_view, self.student_dust = teacher_view, student_dust
        assert engine['optimizer'] == 'AdamW'
        self.optimizer = torch.optim.AdamW(self.parameters, lr=engine['learning_rate'], weight_decay=engine['weight_decay'])
        self.inner_steps = int(engine['inner_steps_per_batch'])
        assert self.settings['teacher_ema_decay'] == engine['teacher_ema_decay']
        assert self.settings['pseudo_label_confidence'] == engine['pseudo_label_confidence']
        assert self.parameter_counts['trainable_parameters'] == 211702

    def _predict(self, model, images):
        model.eval()
        with torch.no_grad():
            return [model([make_input(im, self.cfg)[0]])[0]['instances'].to('cpu') for im in images]

    def _key(self, batch, inner, index, stream):
        return np.random.default_rng(np.random.SeedSequence([self.settings['seed'], batch, inner, index, stream]))

    def adapt_batch(self, images, record_restored=True):
        assert isinstance(images, list) and 0 < len(images) <= 4
        restored = [physics_restore(im, self.l1, True) for im in images] if (
            record_restored or self.teacher_view == 'channel') else None
        # All recorded predictions happen before any update that uses this batch.
        out = dict(student_input=self._predict(self.student, images),
                   teacher_input=self._predict(self.teacher, images))
        if record_restored:
            out['student_restored'] = self._predict(self.student, restored)
        if self.teacher_view == 'raw':
            source = out['teacher_input']
        else:
            views = restored if self.teacher_view == 'channel' else [teacher_image(self.teacher_view, im, self.l1) for im in images]
            out['teacher_view'] = self._predict(self.teacher, views)
            source = out['teacher_view']
        targets = [select_pseudo_labels(p, self.confidence, self.settings['max_pseudo_labels_per_image'],
                                        self.settings['min_box_side']) for p in source]
        from detectron2.utils.events import EventStorage
        b = self.batches_seen
        losses, steps, view_log = [], 0, []
        for k in range(self.inner_steps):
            samples = []
            for idx, (im, lab) in enumerate(zip(images, targets)):
                if not len(lab['classes']):
                    continue
                viewed, info = student_view(self.student_dust, im, self.l0, self._key(b, k, idx, 8100),
                                            self._key(b, k, idx, 8200))
                sample = student_input(viewed, lab, self.cfg, self.settings['augmentation'], self._key(b, k, idx, 3100))[0]
                if info is not None:
                    view_log.append(info['weight'])
                if len(sample['instances']):
                    samples.append((idx, sample))
            if not samples:
                break
            self.optimizer.zero_grad(set_to_none=True)
            self.student.train()
            total = 0.
            try:
                with EventStorage(b):
                    for idx, sample in samples:
                        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                            torch.manual_seed(self.settings['seed'] + 1000*b + 100*k + idx)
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
                   pseudo_labels_per_image=[len(t['classes']) for t in targets],
                   mean_student_view_blend=float(np.mean(view_log)) if view_log else None)
        return out, targets, log
