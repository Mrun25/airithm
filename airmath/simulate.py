"""Air-writing simulator.

Two jobs:

1. Turn a glyph bitmap (an MNIST digit, say) into the *stroke trajectory* a
   hand would leave behind: thin it to a skeleton, walk the skeleton into
   ordered pen strokes, then add the things a real hand does - tremor,
   overshoot, slant, unequal stroke lengths.
2. Draw the operators ('+', '-', '*', '=') as strokes, since no public
   air-writing corpus of operators exists.

The simulator is how this repo can be measured at all without a camera: the
recognition path is fed strokes, not bitmaps, so the numbers in the README are
numbers for stroke input.  They are still simulated strokes, not real ones, and
the README says so.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]
Strokes = List[np.ndarray]

_NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


# ---------------------------------------------------------------- thinning
def thin(binary: np.ndarray, max_iter: int = 200) -> np.ndarray:
    """Zhang-Suen thinning: reduce a binary glyph to a one pixel skeleton."""
    img = (binary > 0).astype(np.uint8)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p = np.pad(img, 1)
            p2, p3, p4 = p[0:-2, 1:-1], p[0:-2, 2:], p[1:-1, 2:]
            p5, p6, p7 = p[2:, 2:], p[2:, 1:-1], p[2:, 0:-2]
            p8, p9 = p[1:-1, 0:-2], p[0:-2, 0:-2]
            neighbours = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            transitions = np.zeros_like(img)
            for a, b in zip(seq, seq[1:]):
                transitions += ((a == 0) & (b == 1)).astype(np.uint8)
            if step == 0:
                cond = ((img == 1) & (neighbours >= 2) & (neighbours <= 6) &
                        (transitions == 1) & (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0))
            else:
                cond = ((img == 1) & (neighbours >= 2) & (neighbours <= 6) &
                        (transitions == 1) & (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0))
            if cond.any():
                img[cond] = 0
                changed = True
        if not changed:
            break
    return img


def _trace(skeleton: np.ndarray, min_points: int = 3) -> List[List[Point]]:
    """Walk a skeleton into ordered polylines (one per pen stroke)."""
    ys, xs = np.nonzero(skeleton)
    remaining = {(int(x), int(y)) for x, y in zip(xs, ys)}
    paths: List[List[Point]] = []

    def free_neighbours(pt):
        return [(pt[0] + dx, pt[1] + dy) for dy, dx in _NEIGHBOURS
                if (pt[0] + dx, pt[1] + dy) in remaining]

    while remaining:
        ends = [p for p in remaining if len(free_neighbours(p)) == 1]
        start = min(ends, key=lambda p: (p[1], p[0])) if ends else min(remaining, key=lambda p: (p[1], p[0]))
        path = [start]
        remaining.discard(start)
        while True:
            cands = free_neighbours(path[-1])
            if not cands:
                break
            if len(path) >= 2:
                d = (path[-1][0] - path[-2][0], path[-1][1] - path[-2][1])
                cands.sort(key=lambda q: -((q[0] - path[-1][0]) * d[0] + (q[1] - path[-1][1]) * d[1]))
            path.append(cands[0])
            remaining.discard(cands[0])
        if len(path) >= min_points:
            paths.append([(float(x), float(y)) for x, y in path])
    return paths


def _resample(points: np.ndarray, n: int) -> np.ndarray:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    dist = np.concatenate([[0.0], np.cumsum(seg)])
    if dist[-1] <= 1e-9:
        return np.repeat(points[:1], n, axis=0)
    target = np.linspace(0.0, dist[-1], n)
    return np.stack([np.interp(target, dist, points[:, 0]),
                     np.interp(target, dist, points[:, 1])], axis=1)


def _normalise(strokes: Sequence[np.ndarray]) -> Strokes:
    """Fit the whole glyph into the unit box, keeping strokes in register."""
    pts = np.concatenate([np.asarray(s, dtype=np.float64) for s in strokes])
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    span = max(float(x1 - x0), float(y1 - y0), 1e-6)
    centre = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
    return [((np.asarray(s, dtype=np.float64) - centre) / span) + 0.5 for s in strokes]


def bitmap_to_strokes(bitmap: np.ndarray, work: int = 96, simplify: float = 1.2) -> Strokes:
    """Bitmap glyph -> stroke polylines in a unit box (0..1, y down)."""
    up = cv2.resize(bitmap, (work, work), interpolation=cv2.INTER_LINEAR)
    up = cv2.GaussianBlur(up, (3, 3), 0)
    skeleton = thin((up > 90).astype(np.uint8))
    paths = _trace(skeleton)
    if not paths:                      # very blobby glyph: fall back to its outline
        contours, _ = cv2.findContours((up > 90).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        if not contours:
            return []
        paths = [[(float(p[0][0]), float(p[0][1])) for p in max(contours, key=len)]]
    # drop skeleton spurs: a few pixels of branch at a junction are not a
    # pen stroke, and once separated they read as an extra symbol
    diag = float(np.hypot(*(np.ptp(np.concatenate([np.asarray(p) for p in paths]), axis=0))))
    min_len = 0.12 * diag
    def path_len(path):
        a = np.asarray(path, dtype=np.float64)
        return float(np.linalg.norm(np.diff(a, axis=0), axis=1).sum()) if len(a) > 1 else 0.0
    kept = [p for p in paths if path_len(p) >= min_len]
    paths = kept or paths

    simplified = []
    for path in paths:
        arr = np.asarray(path, dtype=np.float32).reshape(-1, 1, 2)
        if len(arr) > 2:
            arr = cv2.approxPolyDP(arr, simplify, False)
        simplified.append(_resample(arr.reshape(-1, 2).astype(np.float64), max(6, len(arr))))
    return _normalise(simplified)


# ---------------------------------------------------------------- air-like
def airify(strokes: Sequence[np.ndarray], rng: np.random.Generator, tremor: float = 0.010,
           overshoot: float = 0.05, rotate: float = 0.12, shear: float = 0.10,
           scale_jitter: float = 0.10) -> Strokes:
    """Add hand tremor, overshoot, slant and a little scale jitter."""
    out: Strokes = []
    for s in strokes:
        p = _resample(np.asarray(s, dtype=np.float64), max(10, len(s) * 2))
        n = len(p)
        t = np.linspace(0.0, 1.0, n)
        wobble = np.zeros_like(p)
        for axis in range(2):
            freq = rng.uniform(1.2, 3.2)
            phase = rng.uniform(0.0, 2 * np.pi)
            wobble[:, axis] = tremor * np.sin(2 * np.pi * freq * t + phase)
        p = p + wobble
        if n >= 3 and overshoot > 0:
            head = p[0] - p[1]
            tail = p[-1] - p[-2]
            p[0] = p[0] + overshoot * rng.uniform(0.3, 1.0) * head
            p[-1] = p[-1] + overshoot * rng.uniform(0.3, 1.0) * tail
        angle = rng.normal(0.0, rotate)
        k = rng.normal(0.0, shear)
        scale = 1.0 + rng.normal(0.0, scale_jitter)
        ca, sa = np.cos(angle), np.sin(angle)
        rot = np.array([[ca, -sa], [sa, ca]])
        p = (p - 0.5) @ rot.T + 0.5          # rotate about the glyph centre
        p[:, 0] = p[:, 0] + k * (p[:, 1] - 0.5)
        p = (p - 0.5) * scale + 0.5
        out.append(p)
    return out


# --------------------------------------------------------------- operators
def operator_strokes(symbol: str, rng: np.random.Generator) -> Strokes:
    """Draw an operator as one or two hand-drawn strokes in a unit box."""
    def jitter(sigma=0.015):
        return float(rng.normal(0.0, sigma))

    def line(a, b, bow=0.02):
        mid = ((a[0] + b[0]) / 2 + jitter(bow), (a[1] + b[1]) / 2 + jitter(bow))
        return np.array([a, mid, b], dtype=np.float64)

    half_w = float(np.clip(0.27 * (1 + rng.normal(0, 0.10)), 0.18, 0.34))
    half_h = float(np.clip(0.27 * (1 + rng.normal(0, 0.10)), 0.18, 0.34))
    cx, cy = 0.5 + jitter(0.01), 0.5 + jitter(0.01)
    if symbol == "+":
        strokes = [line((cx - half_w, cy + jitter()), (cx + half_w, cy + jitter())),
                   line((cx + jitter(), cy - half_h), (cx + jitter(), cy + half_h))]
    elif symbol == "-":
        strokes = [line((cx - half_w, cy + jitter()), (cx + half_w, cy + jitter()), bow=0.03)]
    elif symbol in ("*", "x", "×"):
        r = 0.25 * (1 + rng.normal(0, 0.1))
        strokes = [line((cx - r, cy - r), (cx + r, cy + r), bow=0.03),
                   line((cx - r, cy + r), (cx + r, cy - r), bow=0.03)]
    elif symbol == "=":
        gap = float(np.clip(0.115 + rng.normal(0, 0.015), 0.075, 0.16))
        w = float(np.clip(0.33 * (1 + rng.normal(0, 0.08)), 0.24, 0.40))
        strokes = [line((cx - w, cy - gap + jitter()), (cx + w, cy - gap + jitter())),
                   line((cx - w, cy + gap + jitter()), (cx + w, cy + gap + jitter()))]
    else:
        raise ValueError(f"no stroke template for {symbol!r}")
    if rng.random() < 0.5:
        strokes.reverse()
    return [s for s in strokes]


# -------------------------------------------------------------------- font
# Minimal single-stroke digit font, used for tests and for a demo that must not
# depend on the MNIST files being present.
_FONT: Dict[str, List[List[Point]]] = {
    "0": [[(0.5, 0.0), (0.2, 0.15), (0.1, 0.5), (0.2, 0.85), (0.5, 1.0), (0.8, 0.85), (0.9, 0.5), (0.8, 0.15), (0.5, 0.0)]],
    "1": [[(0.3, 0.2), (0.5, 0.0), (0.5, 1.0)]],
    "2": [[(0.15, 0.2), (0.5, 0.0), (0.85, 0.2), (0.8, 0.45), (0.15, 1.0), (0.9, 1.0)]],
    "3": [[(0.15, 0.1), (0.6, 0.0), (0.85, 0.2), (0.5, 0.45), (0.85, 0.7), (0.6, 1.0), (0.15, 0.9)]],
    "4": [[(0.6, 0.0), (0.1, 0.7), (0.9, 0.7)], [(0.65, 0.35), (0.65, 1.0)]],
    "5": [[(0.85, 0.0), (0.25, 0.0), (0.2, 0.45), (0.6, 0.4), (0.85, 0.65), (0.6, 1.0), (0.15, 0.9)]],
    "6": [[(0.75, 0.0), (0.35, 0.35), (0.2, 0.7), (0.4, 1.0), (0.7, 0.9), (0.8, 0.65), (0.5, 0.5), (0.2, 0.65)]],
    "7": [[(0.15, 0.0), (0.85, 0.0), (0.4, 1.0)]],
    "8": [[(0.5, 0.45), (0.2, 0.25), (0.5, 0.0), (0.8, 0.25), (0.5, 0.45), (0.15, 0.7), (0.5, 1.0), (0.85, 0.7), (0.5, 0.45)]],
    "9": [[(0.8, 0.35), (0.5, 0.5), (0.2, 0.35), (0.3, 0.05), (0.7, 0.05), (0.8, 0.4), (0.7, 0.75), (0.45, 1.0)]],
}


def airify_operator(strokes: Sequence[np.ndarray], rng: np.random.Generator) -> Strokes:
    """Operators are drawn tidier than digits: less tilt, less overshoot."""
    return airify(strokes, rng, tremor=0.006, overshoot=0.03, rotate=0.05, shear=0.04)


def font_strokes(symbol: str, rng: np.random.Generator) -> Strokes:
    if symbol in _FONT:
        strokes = [np.asarray(s, dtype=np.float64) for s in _FONT[symbol]]
        return airify(strokes, rng)
    return airify_operator(operator_strokes(symbol, rng), rng)


def symbol_strokes(symbol: str, rng: np.random.Generator,
                   digit_bitmap: np.ndarray | None = None) -> Strokes:
    """Strokes for one symbol: a traced bitmap when one is supplied, else the font."""
    if digit_bitmap is not None and symbol in "0123456789":
        strokes = bitmap_to_strokes(digit_bitmap)
        if strokes:
            return airify(strokes, rng)
    return font_strokes(symbol, rng)


def layout(strokes: Sequence[np.ndarray], cursor: float, height: float, centre_y: float,
           gap: float) -> Tuple[Strokes, float]:
    """Scale a unit symbol to `height` and place it at `cursor`."""
    placed = []
    for s in strokes:
        p = np.asarray(s, dtype=np.float64) - 0.5
        p = p * height + (cursor + height * 0.5, centre_y)
        placed.append(p)
    return placed, cursor + height + gap


# ------------------------------------------------------------------ layout
def equation(tokens: Sequence[str], width: int, height: int, rng: np.random.Generator,
             digit_pool: Dict[str, Sequence[np.ndarray]] | None = None,
             height_frac: float = 0.26, gap_frac: float = 0.26,
             centre_frac: float = 0.42) -> List[List[Tuple[float, float]]]:
    """Lay an expression out as pixel strokes, in drawing order.

    Each symbol is drawn at its own natural width and the gap is a fixed
    fraction of the symbol height, so the ink spacing is what a person writing
    left to right would leave - not a fixed width cell the glyph overflows.
    Returns one list of (x, y) points per stroke, ready for the canvas.
    """
    h = height_frac * height
    gap = gap_frac * h
    centre_y = centre_frac * height

    prepared = []
    for token in tokens:
        bitmap = None
        if digit_pool is not None and token in digit_pool:
            pool = digit_pool[token]
            bitmap = pool[int(rng.integers(0, len(pool)))]
        strokes = symbol_strokes(token, rng, bitmap)
        if not strokes:
            continue
        scaled = [(np.asarray(s, dtype=np.float64) - 0.5) * h for s in strokes]
        allpts = np.concatenate(scaled)
        x0, x1 = float(allpts[:, 0].min()), float(allpts[:, 0].max())
        y0, y1 = float(allpts[:, 1].min()), float(allpts[:, 1].max())
        prepared.append((scaled, x1 - x0, (y0 + y1) / 2.0, x0))

    total = sum(p[1] for p in prepared) + gap * max(0, len(prepared) - 1)
    cursor = (width - total) / 2.0
    out: List[List[Tuple[float, float]]] = []
    for scaled, w, cy, x0 in prepared:
        dx = cursor - x0
        dy = centre_y - cy
        for s in scaled:
            out.append([(float(x + dx), float(y + dy)) for x, y in s])
        cursor += w + gap
    return out


def digit_pool(images: np.ndarray, labels: np.ndarray, per_class: int = 40,
               rng: np.random.Generator | None = None) -> Dict[str, Sequence[np.ndarray]]:
    """A small bank of real MNIST glyphs per digit, for demos and evaluation."""
    rng = rng or np.random.default_rng(0)
    pool: Dict[str, List[np.ndarray]] = {}
    for digit in range(10):
        idx = np.nonzero(labels == digit)[0]
        if len(idx) == 0:
            continue
        pick = rng.permutation(idx)[:per_class]
        pool[str(digit)] = [images[i] for i in pick]
    return pool
