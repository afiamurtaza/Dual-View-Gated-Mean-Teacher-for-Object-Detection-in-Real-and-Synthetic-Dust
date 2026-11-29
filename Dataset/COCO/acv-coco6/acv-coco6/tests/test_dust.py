import numpy as np
import pytest

from dust import bgr_uint8_to_rgb_float, rgb_float_to_bgr_uint8, redegrade, synthesize, transmission

rng = np.random.default_rng(0)
J = rng.random((16, 20, 3), dtype=np.float32)
D = rng.random((16, 20), dtype=np.float32)
A = (0.80, 0.65, 0.45)
BETA = (0.8, 1.0, 1.3)


def test_colour_roundtrip_and_order():
    bgr = np.zeros((2, 2, 3), np.uint8)
    bgr[..., 2] = 255  # pure red in BGR
    rgb = bgr_uint8_to_rgb_float(bgr)
    assert rgb.dtype == np.float32 and rgb[0, 0].tolist() == [1.0, 0.0, 0.0]
    x = rng.integers(0, 256, (5, 7, 3), dtype=np.uint8)
    assert np.array_equal(rgb_float_to_bgr_uint8(bgr_uint8_to_rgb_float(x)), x)


def test_colour_rejects_wrong_input():
    with pytest.raises(ValueError):
        bgr_uint8_to_rgb_float(np.zeros((2, 2, 3), np.float32))


def test_zero_beta_is_identity():
    I, t = synthesize(J, D, (0, 0, 0), A)
    assert np.allclose(I, J) and np.allclose(t, 1)


def test_far_and_dense_goes_to_airlight():
    I, _ = synthesize(J, np.ones_like(D), (60, 60, 60), A)
    assert np.allclose(I, np.array(A, np.float32), atol=1e-6)


def test_transmission_monotone_in_depth():
    d = np.linspace(0, 1, 50, dtype=np.float32).reshape(1, 50)
    t = transmission(d, BETA)
    assert np.all(np.diff(t[0], axis=0) < 0)


@pytest.mark.parametrize("k", [1.0, 1.5, 2.0, 3.0])
def test_redegrade_equals_direct_synthesis(k):
    I, t = synthesize(J, D, BETA, A)
    I_re = redegrade(I, t, A, k)
    I_direct, _ = synthesize(J, D, tuple(k * b for b in BETA), A)
    assert np.allclose(I_re, I_direct, atol=1e-5)
