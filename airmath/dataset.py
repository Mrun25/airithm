"""MNIST loading and the augmentation that bridges towards air writing."""
from __future__ import annotations

import gzip
import os
import struct
from typing import Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _read_images(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        magic, count, rows, cols = struct.unpack(">IIII", fh.read(16))
        assert magic == 2051, magic
        data = np.frombuffer(fh.read(), dtype=np.uint8)
    return data.reshape(count, rows, cols)


def _read_labels(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        magic, count = struct.unpack(">II", fh.read(8))
        assert magic == 2049, magic
        data = np.frombuffer(fh.read(), dtype=np.uint8)
    return data.reshape(count)


def load_mnist(directory: str):
    paths = {k: os.path.join(directory, v) for k, v in FILES.items()}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "MNIST files missing: " + ", ".join(missing) +
            "\nRun: python -m airmath.cli download-data")
    return (_read_images(paths["train_images"]), _read_labels(paths["train_labels"]),
            _read_images(paths["test_images"]), _read_labels(paths["test_labels"]))


def elastic(img: np.ndarray, alpha: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape
    dx = gaussian_filter(rng.uniform(-1, 1, (h, w)), sigma, mode="constant") * alpha
    dy = gaussian_filter(rng.uniform(-1, 1, (h, w)), sigma, mode="constant") * alpha
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    warped = map_coordinates(img.astype(np.float32), (yy + dy, xx + dx), order=1, mode="constant")
    return warped


def air_augment(img: np.ndarray, rng: np.random.Generator, work: int = 56) -> np.ndarray:
    """Make an MNIST digit look more like something written in the air.

    Rotation, slant, elastic bending and a thicker pen.  A fingertip draws
    with a wide, wobbly line and rarely with the tidiness of a scanned form.
    """
    up = cv2.resize(img, (work, work), interpolation=cv2.INTER_LINEAR)
    angle = rng.uniform(-14, 14)
    scale = rng.uniform(0.82, 1.16)
    matrix = cv2.getRotationMatrix2D((work / 2, work / 2), angle, scale)
    matrix[0, 1] += rng.uniform(-0.28, 0.28)          # shear
    up = cv2.warpAffine(up, matrix, (work, work), flags=cv2.INTER_LINEAR, borderValue=0)
    up = elastic(up, alpha=rng.uniform(0.0, 6.0), sigma=rng.uniform(2.0, 5.0), rng=rng)
    roll = rng.random()
    kernel = np.ones((3, 3), np.uint8)
    if roll < 0.55:
        up = cv2.dilate(up, kernel, iterations=int(rng.integers(1, 3)))
    elif roll < 0.75:
        up = cv2.erode(up, kernel, iterations=1)
    down = cv2.resize(up, (28, 28), interpolation=cv2.INTER_AREA)
    return np.clip(down, 0, 255).astype(np.uint8)


def save_png(path: str, patch: np.ndarray) -> None:
    cv2.imwrite(path, patch)


def tile(patches, cols: int = 12, pad: int = 2) -> np.ndarray:
    rows = (len(patches) + cols - 1) // cols
    h = w = patches[0].shape[0]
    out = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad), 255, np.uint8)
    for i, patch in enumerate(patches):
        r, c = divmod(i, cols)
        out[pad + r * (h + pad):pad + r * (h + pad) + h,
            pad + c * (w + pad):pad + c * (w + pad) + w] = 255 - patch
    return out
