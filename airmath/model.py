"""The glyph classifier: a small MLP over pixel + HOG features."""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from .glyph import features

DIGITS = [str(d) for d in range(10)]
OPERATORS = ["+", "-", "*"]
LABELS: List[str] = DIGITS + OPERATORS


@dataclass
class Prediction:
    label: str
    confidence: float
    runner_up: str
    runner_up_confidence: float


class GlyphModel:
    def __init__(self, clf, labels: Sequence[str] = LABELS):
        self.clf = clf
        self.labels = list(labels)

    # -- features ----------------------------------------------------------
    @staticmethod
    def featurize(patches: Sequence[np.ndarray]) -> np.ndarray:
        return np.stack([features(p) for p in patches]).astype(np.float32)

    # -- inference ---------------------------------------------------------
    def predict(self, patch: np.ndarray) -> Prediction:
        return self.predict_batch([patch])[0]

    def predict_batch(self, patches: Sequence[np.ndarray]) -> List[Prediction]:
        if not patches:
            return []
        proba = self.clf.predict_proba(self.featurize(patches))
        classes = list(getattr(self.clf, "classes_", []))
        if classes and isinstance(classes[0], (int, np.integer)):
            names = [self.labels[int(c)] for c in classes]
        else:
            names = [str(c) for c in classes]
        out: List[Prediction] = []
        for row in proba:
            order = np.argsort(row)[::-1]
            out.append(Prediction(label=names[order[0]], confidence=float(row[order[0]]),
                                  runner_up=names[order[1]] if len(order) > 1 else "",
                                  runner_up_confidence=float(row[order[1]]) if len(order) > 1 else 0.0))
        return out

    # -- persistence -------------------------------------------------------
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"labels": self.labels, "clf": self.clf}, fh, protocol=4)

    @classmethod
    def load(cls, path: str) -> "GlyphModel":
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"model not found at {path}; run: python -m airmath.cli train")
        with open(path, "rb") as fh:
            blob = pickle.load(fh)
        return cls(blob["clf"], blob["labels"])
