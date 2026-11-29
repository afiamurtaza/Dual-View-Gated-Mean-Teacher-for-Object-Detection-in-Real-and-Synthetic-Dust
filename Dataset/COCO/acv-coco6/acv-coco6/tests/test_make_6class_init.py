import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_6class_init import BOX_B, BOX_W, CLS_B, CLS_W, slice_head  # noqa: E402


def test_slice_head_keeps_selected_rows_and_background():
    K, D = 80, 8
    rng = np.random.default_rng(0)
    m = {CLS_W: rng.random((K + 1, D)), CLS_B: rng.random(K + 1),
         BOX_W: rng.random((4 * K, D)), BOX_B: rng.random(4 * K), "backbone.x": rng.random(3)}
    idx = [0, 2, 7, 5, 3, 1]
    out = slice_head(m, idx)
    assert out[CLS_W].shape == (7, D) and np.array_equal(out[CLS_W][-1], m[CLS_W][K])  # background last
    assert np.array_equal(out[CLS_B][:6], m[CLS_B][idx])
    assert np.array_equal(out[BOX_W].reshape(6, 4, D), m[BOX_W].reshape(K, 4, D)[idx])
    assert np.array_equal(out[BOX_B].reshape(6, 4), m[BOX_B].reshape(K, 4)[idx])
    assert out["backbone.x"] is m["backbone.x"]
