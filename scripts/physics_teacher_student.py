"""Image-only physics views and the existing adapter teacher/student control loop.

Dark-channel-inspired heuristics, not recovery of true generator parameters.
No dataset/stream/label/severity/depth/manifest access occurs in this module.
"""
from pathlib import Path
import copy
import time
import cv2
import numpy as np
import torch
from dust_validation import PACKAGE, bgr_to_rgb, rgb_to_bgr, redegrade
from teacher_student import GenericTeacherStudent, METHOD_SETTING_KEYS, student_input
from step4_source_data import digest

PHYSICS_KEYS = {'level','fixed_airlight_rgb','dark_channel_patch','omega','transmission_floor',
    'transmission_ceiling','estimate_max_side','smooth_sigma','airlight_fraction',
    'airlight_floor','relative_attenuation_bounds','min_luminance_range',
    'strength_range','max_added_blend','max_rgb_change','strength_seed_offset'}


def validate_settings(settings):
    if not isinstance(settings,dict) or set(settings) != PHYSICS_KEYS:
        raise ValueError('Pass physics hyperparameters only, never evaluator metadata')
    s = copy.deepcopy(settings)
    if type(s['level']) is not int or s['level'] not in (0,1):
        raise ValueError('Physics level must be 0 or 1')
    for key,value in s.items():
        if key == 'level': continue
        array = np.asarray(value)
        if array.dtype.kind not in 'fi' or not np.isfinite(array).all():
            raise ValueError(f'Invalid numeric hyperparameter: {key}')
    a = np.asarray(s['fixed_airlight_rgb'])
    if a.shape != (3,) or not np.all((a >= .1)&(a <= 1)):
        raise ValueError('Fixed RGB airlight must be length three in [0.1,1]')
    for key in ('dark_channel_patch','estimate_max_side','strength_seed_offset'):
        if type(s[key]) is not int or s[key] < 1: raise ValueError(f'Invalid {key}')
    if s['dark_channel_patch']%2 != 1: raise ValueError('Patch must be odd')
    if not (0 < s['omega'] <= 1 and 0 < s['transmission_floor'] < s['transmission_ceiling'] < 1
            and 0 < s['airlight_fraction'] <= 1 and 0 < s['airlight_floor'] < 1
            and 0 <= s['min_luminance_range'] < 1 and s['smooth_sigma'] >= 0
            and 0 < s['max_added_blend'] < 1 and 0 < s['max_rgb_change'] < 1):
        raise ValueError('Invalid numerical bound')
    for key in ('strength_range','relative_attenuation_bounds'):
        if np.asarray(s[key]).shape != (2,): raise ValueError(f'Invalid {key}')
    if not 1 <= s['strength_range'][0] <= s['strength_range'][1] <= 3:
        raise ValueError('Strength range must lie in [1,3]')
    lo,hi = s['relative_attenuation_bounds']
    if not 0 < lo <= 1 <= hi: raise ValueError('Relative attenuation bounds must bracket 1')
    return s


def _local_min(image, patch):
    return cv2.erode(image,np.ones((patch,patch),np.uint8),borderType=cv2.BORDER_REPLICATE)


def estimate_parameters(image_bgr, settings):
    """Estimate from one BGR array only; no ground-truth parameters accepted."""
    s = validate_settings(settings)
    rgb = bgr_to_rgb(image_bgr)
    h,w = rgb.shape[:2]
    scale = min(1.,s['estimate_max_side']/max(h,w))
    small = cv2.resize(rgb,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    patch = min(s['dark_channel_patch'],min(small.shape[:2]))
    patch = max(1,patch if patch%2 else patch-1)
    luminance = small @ np.array([.2126,.7152,.0722],np.float32)
    luminance_range = float(np.percentile(luminance,95)-np.percentile(luminance,5))
    a = np.asarray(s['fixed_airlight_rgb'],np.float32)
    fallback = 'low_luminance_dynamic_range' if luminance_range < s['min_luminance_range'] else None
    airlight_candidates = 0
    if s['level'] == 1 and fallback is None:
        dark = _local_min(small.min(axis=2),patch).reshape(-1)
        airlight_candidates = max(1,int(np.ceil(len(dark)*s['airlight_fraction'])))
        indices = np.argpartition(dark,len(dark)-airlight_candidates)[-airlight_candidates:]
        # Robust project variant: median RGB of the brightest quarter of the
        # dark-channel candidates, rather than a single brightest pixel.
        pixels = small.reshape(-1,3)[indices]
        order = np.argsort(pixels @ np.array([.2126,.7152,.0722],np.float32),kind='stable')
        chosen = pixels[order[-max(1,int(np.ceil(len(order)/4))):]]
        a = np.median(chosen,axis=0).astype(np.float32)
        if np.any(a < s['airlight_floor']):
            fallback = 'airlight_too_dark_for_stable_normalization'
            a = np.asarray(s['fixed_airlight_rgb'],np.float32)
        a = np.clip(a,s['airlight_floor'],1.)
    ratios = np.ones(3,np.float32)
    if fallback:
        # Identity dust view; the ordinary shared flip and student loop still run.
        t = np.ones((h,w,3),np.float32)
    else:
        local = _local_min(small/a[None,None,:],patch)
        base = np.clip(1-s['omega']*local.min(axis=2),s['transmission_floor'],s['transmission_ceiling'])
        if s['level'] == 0:
            # One scalar shared by every position and colour channel.
            t = np.full((h,w,3),np.median(base),np.float32)
        else:
            # Project heuristic: channel dark-pixel evidence suggests relative
            # optical attenuation. This can confuse object colour with dust.
            channel_t = np.clip(1-s['omega']*local,s['transmission_floor'],s['transmission_ceiling'])
            channel_tau = np.median(-np.log(channel_t),axis=(0,1))
            ratios = np.clip(channel_tau/max(float(channel_tau.mean()),1e-6),
                             *s['relative_attenuation_bounds']).astype(np.float32)
            tau = -np.log(base)
            if s['smooth_sigma'] > 0:
                tau = cv2.GaussianBlur(tau,(0,0),s['smooth_sigma'],borderType=cv2.BORDER_REPLICATE)
            tau = cv2.resize(tau,(w,h),interpolation=cv2.INTER_LINEAR)
            # Bound the shared optical depth before applying channel ratios,
            # preserving t_c=exp(-r_c*tau(x)) even at the numerical floor.
            tau = np.clip(tau,0,-np.log(s['transmission_floor'])/float(ratios.max()))
            t = np.exp(-tau[...,None]*ratios).astype(np.float32)
    assert t.shape == rgb.shape and np.isfinite(t).all() and np.all((t>0)&(t<=1))
    return dict(transmission_rgb=np.ascontiguousarray(t),airlight_rgb=a,
        attenuation_rgb_relative=ratios, fallback_reason=fallback,
        luminance_range=luminance_range,working_shape=list(small.shape[:2]),
        airlight_candidate_pixels=airlight_candidates)


def make_physics_view(image_bgr, rng, settings):
    """Image-only view with a global exponent cap, preserving the t**k model."""
    s = validate_settings(settings)
    started = time.perf_counter()
    rgb = bgr_to_rgb(image_bgr)
    estimate = estimate_parameters(image_bgr,s)
    t,a = estimate['transmission_rgb'],estimate['airlight_rgb']
    requested = float(rng.uniform(*s['strength_range']))
    distance = float(np.max(np.abs(rgb-a)))
    # q >= q_floor bounds both blend weight and maximum absolute RGB change.
    q_floor = max(1-s['max_added_blend'],1-s['max_rgb_change']/max(distance,1e-12))
    tau_max = float(-np.log(float(t.min())))
    delta = min(requested-1,-np.log(q_floor)/tau_max) if tau_max > 0 else 0.
    effective = float(1.+delta)
    output = redegrade(rgb,t,a,effective)
    q = np.power(t,effective-1)
    maximum_change = float(np.max(np.abs(output-rgb)))
    assert float(q.min()) >= q_floor-1e-6
    assert maximum_change <= s['max_rgb_change']+1e-6
    details = dict(level=s['level'],airlight_rgb=a.tolist(),
        attenuation_rgb_relative=estimate['attenuation_rgb_relative'].tolist(),
        transmission_min=float(t.min()),transmission_median=float(np.median(t)),
        transmission_max=float(t.max()),spatial_transmission_std=float(t.mean(axis=2).std()),
        mean_channel_transmission_std=float(t.std(axis=2).mean()),
        requested_k=requested,effective_k=effective,strength_capped=bool(effective<requested-1e-8),
        added_blend_max=float(1-q.min()),max_rgb_change=maximum_change,
        mean_rgb_change=float(np.abs(output-rgb).mean()),fallback_reason=estimate['fallback_reason'],
        luminance_range=estimate['luminance_range'],working_shape=estimate['working_shape'],
        airlight_candidate_pixels=estimate['airlight_candidate_pixels'],
        estimate_and_view_seconds=time.perf_counter()-started)
    return rgb_to_bgr(output),estimate,details


class PhysicsTeacherStudent(GenericTeacherStudent):
    """Same adapt_batch/predict/SGD/EMA loop; only student-view hook differs."""
    checkpoint_schema = 'physics-teacher-student-v1'

    def __init__(self, root, settings, physics_settings):
        self.physics_settings = validate_settings(physics_settings)
        # Reject model metadata before constructing either detector.
        assert set(settings)==set(METHOD_SETTING_KEYS), 'Pass model hyperparameters only'
        super().__init__(root,settings)
        self.physics_rng = np.random.default_rng(settings['seed']+self.physics_settings['strength_seed_offset'])

    def prepare_student_input(self,image,labels):
        view,_,physics = make_physics_view(image,self.physics_rng,self.physics_settings)
        sample,strong,boxes,details = student_input(view,labels,self.cfg,
            self.settings['augmentation'],self.rng,apply_photometric=False)
        details.update(physics=physics,pseudo_labels_before_view=len(labels['classes']),
                       pseudo_labels_after_geometry=len(sample['instances']))
        return sample,strong,boxes,details

    def reset(self):
        super().reset()
        self.physics_rng = np.random.default_rng(self.settings['seed']+self.physics_settings['strength_seed_offset'])

    def dependency_hashes(self):
        folder = Path(__file__).resolve().parent
        return {**{name:digest(folder/name) for name in ('physics_teacher_student.py','dust_validation.py')},
                **{f'supplied_dust/{name}':digest(PACKAGE/'dust'/name) for name in ('physics.py','colour.py')}}

    def checkpoint_metadata(self):
        return dict(**super().checkpoint_metadata(),physics_settings=self.physics_settings,
            physics_rng=copy.deepcopy(self.physics_rng.bit_generator.state),
            physics_dependency_sha256=self.dependency_hashes())

    def validate_checkpoint_metadata(self,state):
        super().validate_checkpoint_metadata(state)
        assert state['physics_settings']==self.physics_settings,'Physics checkpoint settings differ'
        assert state['physics_dependency_sha256']==self.dependency_hashes(),'Physics dependencies differ'

    def load_checkpoint(self,path):
        super().load_checkpoint(path)
        state = torch.load(path,map_location='cpu',weights_only=True)
        self.physics_rng.bit_generator.state = state['physics_rng']
