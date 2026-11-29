"""Strict project boundary around the frozen RGB NumPy dust implementation.

This is validation infrastructure, not a parameter estimator or adaptation method.
No metadata, filenames, severity, labels or depth caches are accepted here.
"""
from pathlib import Path
import types
import warnings
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'Dataset/COCO/acv-coco6/acv-coco6'


def _source_module(name, filename):
    # Execute the supplied source without importing its package or writing pyc.
    path = PACKAGE / 'dust' / filename
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
    return module


raw_physics = _source_module('_step7_supplied_physics', 'physics.py')
raw_colour = _source_module('_step7_supplied_colour', 'colour.py')


def _float_array(value, name, low=None, high=None):
    a = np.asarray(value)
    if a.dtype.kind != 'f' or not a.size or not np.isfinite(a).all():
        raise ValueError(f'{name} must be a nonempty finite real floating array')
    if low is not None and np.any(a < low):
        raise ValueError(f'{name} must be >= {low}')
    if high is not None and np.any(a > high):
        raise ValueError(f'{name} must be <= {high}')
    if np.any(np.abs(a) > np.finfo(np.float32).max):
        raise ValueError(f'{name} must be representable in float32')
    return np.ascontiguousarray(a, dtype=np.float32)


def _image(rgb):
    a = _float_array(rgb, 'RGB image', 0, 1)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError('RGB image must be HxWx3')
    return a


def _vector(value, name, low=0, high=None):
    # Numeric length-three parameter lists are convenient; image arrays stay strict.
    a = np.asarray(value)
    if a.shape != (3,) or a.dtype.kind not in 'fi':
        raise ValueError(f'{name} must be a numeric length-three RGB vector')
    return _float_array(a.astype(np.float64), name, low, high)


def bgr_to_rgb(image_bgr):
    if (not isinstance(image_bgr, np.ndarray) or image_bgr.dtype != np.uint8
            or image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or not image_bgr.size):
        raise ValueError('Detector image must be nonempty HxWx3 BGR uint8')
    return np.ascontiguousarray(raw_colour.bgr_uint8_to_rgb_float(image_bgr))


def rgb_to_bgr(image_rgb):
    return np.ascontiguousarray(raw_colour.rgb_float_to_bgr_uint8(_image(image_rgb)))


def transmission(depth, beta_rgb):
    d = _float_array(depth, 'normalized depth', 0, 1)
    if d.ndim != 2:
        raise ValueError('Normalized depth must be HxW')
    beta = _vector(beta_rgb, 'beta')
    # Extreme valid-real attenuation can underflow to zero in the supplied float32
    # calculation. Reject that result; silently flooring it would change the model.
    with np.errstate(under='ignore', over='ignore', invalid='ignore'):
        t = raw_physics.transmission(d, beta)
    if not np.isfinite(t).all() or np.any(t <= 0) or np.any(t > 1):
        raise ValueError('Transmission must remain finite in (0,1] in float32')
    return t


def synthesize(image_rgb, depth, beta_rgb, airlight_rgb):
    j = _image(image_rgb)
    t = transmission(depth, beta_rgb)
    if t.shape != j.shape:
        raise ValueError('Depth must match the image spatial dimensions exactly')
    a = _vector(airlight_rgb, 'airlight', 0, 1)
    image, supplied_t = raw_physics.synthesize(j, np.asarray(depth), beta_rgb, a)
    if not np.array_equal(t, supplied_t) or not np.isfinite(image).all():
        raise ValueError('Invalid supplied synthesis output')
    return np.ascontiguousarray(image), t


def redegrade(image_rgb, transmission_rgb, airlight_rgb, k):
    image = _image(image_rgb)
    t = _float_array(transmission_rgb, 'transmission', 0, 1)
    if t.ndim != 3 or t.shape[:2] != image.shape[:2] or t.shape[2] not in (1, 3):
        raise ValueError('Transmission must match HxWx1 or HxWx3; no spatial broadcasting')
    if np.any(t <= 0):
        raise ValueError('Transmission must be strictly positive after float32 conversion')
    a = _vector(airlight_rgb, 'airlight', 0, 1)
    factor = np.asarray(k)
    if (factor.ndim != 0 or factor.dtype.kind not in 'fi'
            or not np.isfinite(factor) or factor < 1
            or factor > np.finfo(np.float32).max):
        raise ValueError('k must be a finite scalar >= 1 representable in float32')
    output = raw_physics.redegrade(image, t, a, float(factor))
    if output.shape != image.shape or not np.isfinite(output).all():
        raise ValueError('Invalid supplied re-degradation output')
    return np.ascontiguousarray(output)


def redegrade_bgr(image_bgr, transmission_rgb, airlight_rgb, k):
    """Colour/range bridge only. Caller must estimate or assume t and A later.

    t and A are ALWAYS RGB, even though input/output images are BGR.
    Does not resize, flip, update boxes or access evaluator metadata.
    """
    return rgb_to_bgr(redegrade(bgr_to_rgb(image_bgr), transmission_rgb, airlight_rgb, k))


def invalid_input_audit():
    """Observe raw behaviour and verify that the strict boundary rejects each case."""
    image = np.full((3, 4, 3), .4, np.float32)
    depth = np.full((3, 4), .5, np.float32)
    t = np.full_like(image, .7)
    a = [.8, .65, .45]
    cases = [
        ('k below one', lambda: raw_physics.redegrade(image,t,a,.5), lambda: redegrade(image,t,a,.5)),
        ('NaN strength', lambda: raw_physics.redegrade(image,t,a,np.nan), lambda: redegrade(image,t,a,np.nan)),
        ('infinite strength', lambda: raw_physics.redegrade(image,t,a,np.inf), lambda: redegrade(image,t,a,np.inf)),
        ('negative transmission', lambda: raw_physics.redegrade(image,-t,a,1.5), lambda: redegrade(image,-t,a,1.5)),
        ('zero transmission', lambda: raw_physics.redegrade(image,t*0,a,2), lambda: redegrade(image,t*0,a,2)),
        ('transmission above one', lambda: raw_physics.redegrade(image,t*2,a,2), lambda: redegrade(image,t*2,a,2)),
        ('NaN image', lambda: raw_physics.redegrade(image*np.nan,t,a,2), lambda: redegrade(image*np.nan,t,a,2)),
        ('uint8 passed to physics', lambda: raw_physics.redegrade(np.full(image.shape,128,np.uint8),t,a,2), lambda: redegrade(np.full(image.shape,128,np.uint8),t,a,2)),
        ('negative beta', lambda: raw_physics.transmission(depth,[-1,1,1]), lambda: transmission(depth,[-1,1,1])),
        ('negative depth', lambda: raw_physics.transmission(-depth,[1,1,1]), lambda: transmission(-depth,[1,1,1])),
        ('depth above one', lambda: raw_physics.transmission(depth*3,[1,1,1]), lambda: transmission(depth*3,[1,1,1])),
        ('airlight above one', lambda: raw_physics.redegrade(image,t,[2,2,2],2), lambda: redegrade(image,t,[2,2,2],2)),
        ('spatial broadcast', lambda: raw_physics.redegrade(image,t[:1],a,2), lambda: redegrade(image,t[:1],a,2)),
        ('float32 t underflow', lambda: raw_physics.transmission(depth,[1000]*3), lambda: transmission(depth,[1000]*3)),
        ('NaN RGB conversion', lambda: raw_colour.rgb_float_to_bgr_uint8(image*np.nan), lambda: rgb_to_bgr(image*np.nan)),
        ('integer RGB conversion', lambda: raw_colour.rgb_float_to_bgr_uint8(np.ones(image.shape,np.uint8)), lambda: rgb_to_bgr(np.ones(image.shape,np.uint8))),
    ]
    rows = []
    for name, raw, safe in cases:
        with warnings.catch_warnings(record=True) as caught, np.errstate(all='ignore'):
            warnings.simplefilter('always')
            try:
                result = raw()
                finite = bool(np.isfinite(result).all())
                observed = f'returned {result.dtype}, finite={finite}, range=[{np.nanmin(result):g},{np.nanmax(result):g}]'
            except Exception as error:
                observed = f'{type(error).__name__}: {error}'
        try:
            safe()
        except ValueError as error:
            rejection = str(error)
        else:
            raise AssertionError(f'Wrapper accepted invalid case: {name}')
        rows.append(dict(case=name, supplied_behavior=observed,
                         warnings=[str(w.message) for w in caught], wrapper='ValueError', reason=rejection))
    return rows
