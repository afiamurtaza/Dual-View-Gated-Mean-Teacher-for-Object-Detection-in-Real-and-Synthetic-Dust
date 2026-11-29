"""THE single place where colour order and pixel range are converted (Dataset/README.md, COCO rule 6).

Detectron2 / OpenCV images: BGR, uint8, [0, 255], shape (H, W, 3).
Physics code (J, I, A):     RGB, float32, [0, 1],  shape (H, W, 3); A is shape (3,) RGB.
"""
from __future__ import annotations

import numpy as np


def bgr_uint8_to_rgb_float(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected HxWx3 uint8 BGR, got {img.dtype} {img.shape}")
    return img[..., ::-1].astype(np.float32) / 255.0


def rgb_float_to_bgr_uint8(img: np.ndarray) -> np.ndarray:
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB float, got {img.shape}")
    return np.clip(np.rint(img[..., ::-1] * 255.0), 0, 255).astype(np.uint8)
