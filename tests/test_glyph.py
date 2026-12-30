import numpy as np

from airmath.canvas import Stroke
from airmath.glyph import features, group_to_patch, hog


def _square(size=120, offset=50):
    pts = [(offset, offset), (offset + size, offset),
           (offset + size, offset + size), (offset, offset + size)]
    return [Stroke(pts, thickness=8)]


def test_patch_is_28x28_and_normalised():
    patch = group_to_patch(_square())
    assert patch.shape == (28, 28)
    assert patch.dtype == np.uint8
    assert patch.max() > 100


def test_ink_is_framed_like_mnist():
    patch = group_to_patch(_square())
    rows = np.nonzero(patch.sum(axis=1) > 0)[0]
    cols = np.nonzero(patch.sum(axis=0) > 0)[0]
    assert 18 <= rows.max() - rows.min() + 1 <= 22
    assert 18 <= cols.max() - cols.min() + 1 <= 22


def test_patch_is_translation_invariant():
    a = group_to_patch(_square(offset=50))
    b = group_to_patch(_square(offset=300))
    assert np.array_equal(a, b)


def test_features_are_finite_and_normalised():
    vec = features(group_to_patch(_square()))
    assert vec.ndim == 1
    assert np.isfinite(vec).all()
    assert 0.9 <= float(np.linalg.norm(hog(group_to_patch(_square())))) <= 1.01
