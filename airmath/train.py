"""Train the glyph classifier and report what it actually scores.

Training data
  * MNIST digits, as-is and air-augmented (rotation, slant, elastic bend,
    thicker pen) - real handwriting, adapted towards stroke input.
  * operators '+', '-', '*' drawn by the stroke simulator, because there is no
    public corpus of air-written operators.

The accuracy printed here is on MNIST test digits and on simulated operator
strokes.  Accuracy on air-written digits is measured separately, through the
whole pipeline, by `python -m airmath.cli eval`.
"""
from __future__ import annotations

import json
import os
import time
from typing import List, Tuple

import numpy as np
from sklearn.neural_network import MLPClassifier

from . import dataset, simulate
from .canvas import Stroke
from .glyph import group_to_patch
from .model import LABELS, GlyphModel

MODEL_PATH = "models/glyph_model.pkl"
METRICS_PATH = "models/train_metrics.json"


def _patch_from_unit_strokes(strokes, size: float = 200.0, offset: float = 100.0) -> np.ndarray:
    objs = [Stroke([tuple(p) for p in (np.asarray(s, dtype=np.float64) * size + offset)]) for s in strokes]
    return group_to_patch(objs)


def build_operator_set(rng: np.random.Generator, per_class: int) -> Tuple[np.ndarray, List[str]]:
    patches, labels = [], []
    for op in ("+", "-", "*"):
        for _ in range(per_class):
            strokes = simulate.airify_operator(simulate.operator_strokes(op, rng), rng)
            patches.append(_patch_from_unit_strokes(strokes))
            labels.append(op)
    return np.stack(patches), labels


def build_air_digit_set(bitmaps: np.ndarray, labels: np.ndarray,
                        rng: np.random.Generator) -> Tuple[np.ndarray, List[str]]:
    """Trace MNIST digits into strokes and render them back through the pipeline."""
    patches, out = [], []
    for bitmap, label in zip(bitmaps, labels):
        strokes = simulate.bitmap_to_strokes(bitmap)
        if not strokes:
            continue
        air = simulate.airify(strokes, rng)
        patches.append(_patch_from_unit_strokes(air))
        out.append(str(label))
    return np.stack(patches), out


def main(mnist_dir: str = "data/mnist", n_mnist: int = 30000, n_aug: int = 24000,
         n_air: int = 15000, n_ops: int = 1500, seed: int = 20261230) -> dict:
    rng = np.random.default_rng(seed)
    started = time.time()
    Xtr, ytr, Xte, yte = dataset.load_mnist(mnist_dir)

    idx = rng.permutation(len(Xtr))[:n_mnist]
    base = Xtr[idx]
    base_labels = [str(v) for v in ytr[idx]]

    print(f"air-augmenting {n_aug} digits ...", flush=True)
    aug_idx = rng.integers(0, len(base), n_aug)
    aug = np.stack([dataset.air_augment(base[i], rng) for i in aug_idx])
    aug_labels = [base_labels[i] for i in aug_idx]

    print(f"tracing {n_air} digits into air strokes ...", flush=True)
    air_idx = rng.integers(0, len(base), n_air)
    air_patches, air_labels = build_air_digit_set(base[air_idx], np.array([int(base_labels[i]) for i in air_idx]), rng)

    print(f"drawing {n_ops * 3} operator strokes ...", flush=True)
    op_patches, op_labels = build_operator_set(rng, n_ops)

    patches = np.concatenate([base, aug, air_patches, op_patches])
    labels = base_labels + aug_labels + air_labels + op_labels
    print(f"training on {len(patches)} glyphs", flush=True)

    X = GlyphModel.featurize(patches)
    y = np.array([LABELS.index(l) for l in labels], dtype=np.int32)
    clf = MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu", alpha=1e-4,
                        batch_size=128, learning_rate_init=1e-3, max_iter=60,
                        early_stopping=True, n_iter_no_change=6, random_state=seed, verbose=False)
    clf.fit(X, y)

    model = GlyphModel(clf)
    model.save(MODEL_PATH)

    # --- honest reference points -----------------------------------------
    test_n = 2000
    test_idx = rng.permutation(len(Xte))[:test_n]
    mnist_pred = [LABELS[int(c)] for c in clf.predict(GlyphModel.featurize(Xte[test_idx]))]
    mnist_acc = float((np.array(mnist_pred) == np.array([str(v) for v in yte[test_idx]])).mean())

    op_test_patches, op_test_labels = build_operator_set(np.random.default_rng(seed + 1), 200)
    op_pred = [LABELS[int(c)] for c in clf.predict(GlyphModel.featurize(op_test_patches))]
    op_acc = float((np.array(op_pred) == np.array(op_test_labels)).mean())

    metrics = {
        "train_glyphs": int(len(patches)),
        "train_seconds": round(time.time() - started, 1),
        "mlp_iterations": int(clf.n_iter_),
        "mnist_test_accuracy": mnist_acc,
        "mnist_test_samples": test_n,
        "operator_accuracy": op_acc,
        "operator_test_samples": int(len(op_test_labels)),
        "labels": LABELS,
    }
    os.makedirs("models", exist_ok=True)
    with open(METRICS_PATH, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
