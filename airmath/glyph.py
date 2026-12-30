"""Turn a symbol group into a 28x28 image the way MNIST digits are framed.

The normalisation matters: recognition only generalises from MNIST if the
symbol is cropped to its ink, scaled so its longest side is 20 px, and placed
in a 28x28 box centred on its centre of mass.  That is exactly what the MNIST
preparation does, so the same treatment is applied here.
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .canvas import Stroke

PATCH = 28
INNER = 20
WORK = 112
PAD = 10


def render_group(strokes: Sequence[Stroke], work: int = WORK, pad: int = PAD,
                 thickness_ratio: float = 0.075) -> np.ndarray:
    """Rasterise a group into a square working image, aspect preserved."""
    pts = np.concatenate([np.asarray(s.points, dtype=np.float64) for s in strokes])
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    span = max(x1 - x0, y1 - y0, 1e-6)
    scale = (work - 2 * pad) / span
    thick = max(2, int(round(thickness_ratio * span * scale)))
    img = np.zeros((work, work), dtype=np.uint8)
    for stroke in strokes:
        p = (np.asarray(stroke.points, dtype=np.float64) - (x0, y0)) * scale + pad
        p = np.round(p).astype(np.int32)
        if len(p) == 1:
            cv2.circle(img, tuple(p[0]), max(1, thick // 2), 255, -1, lineType=cv2.LINE_AA)
        else:
            cv2.polylines(img, [p.reshape(-1, 1, 2)], False, 255, thick, lineType=cv2.LINE_AA)
    return img


def to_mnist_frame(img: np.ndarray, size: int = PATCH, inner: int = INNER) -> np.ndarray:
    """Crop to ink, scale longest side to `inner`, centre on centre of mass."""
    out = np.zeros((size, size), dtype=np.uint8)
    ys, xs = np.nonzero(img > 32)
    if len(xs) == 0:
        return out
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = inner / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    total = float(small.sum())
    if total <= 0:
        return out
    grid_y, grid_x = np.indices(small.shape)
    cy = float((small * grid_y).sum() / total)
    cx = float((small * grid_x).sum() / total)
    ox = int(round(size / 2.0 - cx))
    oy = int(round(size / 2.0 - cy))
    ox = min(max(ox, 0), size - nw)
    oy = min(max(oy, 0), size - nh)
    out[oy:oy + nh, ox:ox + nw] = small
    return out


def group_to_patch(strokes: Sequence[Stroke], size: int = PATCH) -> np.ndarray:
    return to_mnist_frame(render_group(strokes), size=size)


def hog(patch: np.ndarray, cells: int = 7, bins: int = 9) -> np.ndarray:
    """Small dense HOG descriptor: gradient orientation histograms per cell."""
    g = patch.astype(np.float32) / 255.0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    cell = patch.shape[0] // cells
    feats = []
    for cy in range(cells):
        for cx in range(cells):
            m = mag[cy * cell:(cy + 1) * cell, cx * cell:(cx + 1) * cell].ravel()
            a = ang[cy * cell:(cy + 1) * cell, cx * cell:(cx + 1) * cell].ravel()
            idx = np.clip((a / (np.pi / bins)).astype(np.int32), 0, bins - 1)
            hist = np.bincount(idx, weights=m, minlength=bins)
            feats.append(hist)
    f = np.concatenate(feats).astype(np.float32)
    n = float(np.linalg.norm(f))
    return f / n if n > 0 else f


def features(patch: np.ndarray) -> np.ndarray:
    """Pixel intensities plus HOG, as one float32 vector."""
    pix = patch.astype(np.float32).ravel() / 255.0
    return np.concatenate([pix, hog(patch)])
