"""A persistent ink canvas plus the strokes that produced it.

The canvas keeps two things in step: a raster layer that is cheap to composite
over a video frame, and the vector strokes that segmentation and recognition
work from.  Strokes survive across frames, which is what makes air writing
usable at all - a fingertip seen in one frame is a dot, not a symbol.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]


@dataclass
class Stroke:
    points: List[Point] = field(default_factory=list)
    thickness: int = 8

    def add(self, x: float, y: float) -> None:
        self.points.append((float(x), float(y)))

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return min(xs), min(ys), max(xs), max(ys)

    @property
    def length(self) -> float:
        if len(self.points) < 2:
            return 0.0
        pts = np.asarray(self.points, dtype=np.float64)
        return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())

    def translated(self, dx: float, dy: float) -> "Stroke":
        return Stroke([(x + dx, y + dy) for x, y in self.points], self.thickness)


class InkCanvas:
    """Raster ink layer with an undo stack of strokes."""

    def __init__(self, width: int, height: int, thickness: int = 8,
                 min_stroke_length: float = 14.0, color: Tuple[int, int, int] = (90, 255, 130)):
        self.width = int(width)
        self.height = int(height)
        self.thickness = int(thickness)
        self.min_stroke_length = float(min_stroke_length)
        self.color = color
        self.ink = np.zeros((self.height, self.width), dtype=np.uint8)
        self.strokes: List[Stroke] = []
        self._current: Optional[Stroke] = None

    # -- drawing -----------------------------------------------------------
    def pen_down(self, x: float, y: float) -> None:
        self._current = Stroke(thickness=self.thickness)
        self._current.add(x, y)
        cv2.circle(self.ink, (int(round(x)), int(round(y))),
                   max(1, self.thickness // 2), 255, -1, lineType=cv2.LINE_AA)

    def pen_move(self, x: float, y: float) -> None:
        if self._current is None:
            self.pen_down(x, y)
            return
        last = self._current.points[-1]
        self._current.add(x, y)
        cv2.line(self.ink, (int(round(last[0])), int(round(last[1]))),
                 (int(round(x)), int(round(y))), 255, self.thickness, lineType=cv2.LINE_AA)

    def pen_up(self) -> Optional[Stroke]:
        """Finish the current stroke; returns it if it was long enough to keep."""
        stroke, self._current = self._current, None
        if stroke is None:
            return None
        if stroke.length < self.min_stroke_length:
            self._erase_stroke(stroke)
            return None
        self.strokes.append(stroke)
        return stroke

    @property
    def drawing(self) -> bool:
        return self._current is not None

    # -- editing -----------------------------------------------------------
    def _erase_stroke(self, stroke: Stroke) -> None:
        for a, b in zip(stroke.points, stroke.points[1:]):
            cv2.line(self.ink, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 0,
                     self.thickness + 2, lineType=cv2.LINE_AA)
        for x, y in stroke.points:
            cv2.circle(self.ink, (int(x), int(y)), self.thickness // 2 + 1, 0, -1, lineType=cv2.LINE_AA)

    def clear(self) -> None:
        self.ink[:] = 0
        self.strokes.clear()
        self._current = None

    def undo(self) -> Optional[Stroke]:
        if not self.strokes:
            return None
        stroke = self.strokes.pop()
        self.drop_strokes([])   # rebuild from the remaining strokes, no residue
        return stroke

    def drop_strokes(self, strokes: Sequence[Stroke]) -> None:
        keep = [s for s in self.strokes if all(s is not k for k in strokes)]
        self.ink[:] = 0
        for s in keep:
            for a, b in zip(s.points, s.points[1:]):
                cv2.line(self.ink, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 255,
                         s.thickness, lineType=cv2.LINE_AA)
        self.strokes = keep

    # -- output ------------------------------------------------------------
    def overlay(self, frame: np.ndarray, alpha: float = 1.0) -> np.ndarray:
        mask = self.ink > 40
        if not mask.any():
            return frame
        out = frame
        colour = np.array(self.color, dtype=np.float32)
        blended = out[mask].astype(np.float32) * (1 - alpha) + colour * alpha
        out[mask] = blended.astype(np.uint8)
        return out
