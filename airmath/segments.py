"""Split the strokes on the canvas into one group per written symbol.

Air writing gives us pen-up events for free: every time the fingertip is
lifted, the stroke that just ended belongs to the symbol being written.  A
symbol can be several strokes though ('+' is two, '=' is two, '4' often two),
so strokes are merged back together when their horizontal extents overlap or
sit within a small gap.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .canvas import Stroke

BBox = Tuple[float, float, float, float]


@dataclass
class SymbolGroup:
    strokes: List[Stroke]

    @property
    def bbox(self) -> BBox:
        boxes = [s.bbox for s in self.strokes]
        return (min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes))

    @property
    def width(self) -> float:
        b = self.bbox
        return b[2] - b[0]

    @property
    def height(self) -> float:
        b = self.bbox
        return b[3] - b[1]

    @property
    def center_x(self) -> float:
        b = self.bbox
        return (b[0] + b[2]) / 2.0


def group_strokes(strokes: Sequence[Stroke], gap_ratio: float = 0.20,
                  absorb_ratio: float = 0.0) -> List[SymbolGroup]:
    """Merge strokes into symbol groups, ordered left to right."""
    if not strokes:
        return []
    boxes = [(s, s.bbox) for s in strokes]
    heights = sorted(b[3] - b[1] for _, b in boxes)
    median_h = heights[len(heights) // 2] or 1.0
    gap = gap_ratio * median_h

    ordered = sorted(boxes, key=lambda sb: sb[1][0])
    groups: List[List[Stroke]] = []
    x_end = None
    for stroke, box in ordered:
        if groups and box[0] <= x_end + gap:
            groups[-1].append(stroke)
            x_end = max(x_end, box[2])
        else:
            groups.append([stroke])
            x_end = box[2]
    merged = sorted((SymbolGroup(g) for g in groups), key=lambda g: g.center_x)
    if absorb_ratio > 0:
        merged = _absorb_fragments(merged, absorb_ratio)
    return merged


def _absorb_fragments(groups: List[SymbolGroup], ratio: float) -> List[SymbolGroup]:
    """Fold a sliver of ink back into the symbol it came from.

    Skeleton tracing sometimes leaves a digit as two strokes with a gap
    between them; on its own the sliver reads as an extra digit.  A group much
    narrower than the other symbols, sitting close to a neighbour, is part of
    that neighbour.
    """
    if len(groups) < 2:
        return groups
    heights = sorted(g.height for g in groups)
    reference = heights[len(heights) // 2] or 1.0
    out: List[SymbolGroup] = []
    for group in groups:
        if out and group.width < ratio * reference:
            gap = group.bbox[0] - out[-1].bbox[2]
            if gap < 0.55 * reference:
                out[-1] = SymbolGroup(out[-1].strokes + group.strokes)
                continue
        out.append(group)
    return out


def _is_horizontal(bbox: BBox, max_slope: float = 0.45) -> bool:
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    return w > 0 and h <= max_slope * w


def is_equals(group: SymbolGroup, max_strokes: int = 3) -> bool:
    """Geometric test for a drawn '='.

    Two (or three) short horizontal bars, stacked with clear vertical
    separation and overlapping in x.  This is checked on the strokes rather
    than by the classifier so the trigger for evaluation does not depend on a
    learned label.
    """
    strokes = group.strokes
    if not 2 <= len(strokes) <= max_strokes:
        return False
    boxes = sorted((s.bbox for s in strokes), key=lambda b: (b[1] + b[3]) / 2.0)
    if not all(_is_horizontal(b) for b in boxes):
        return False

    # the bars have to be stacked, each clearly below the one above it
    heights = [b[3] - b[1] for b in boxes]
    for lower, upper in zip(boxes, boxes[1:]):
        lower_c = (lower[1] + lower[3]) / 2.0
        upper_c = (upper[1] + upper[3]) / 2.0
        thickness = max(heights[boxes.index(lower)], heights[boxes.index(upper)], 1.0)
        if upper_c - lower_c < 0.5 * thickness:
            return False

    # and they have to sit on top of each other horizontally
    for lower, upper in zip(boxes, boxes[1:]):
        overlap = min(lower[2], upper[2]) - max(lower[0], upper[0])
        narrower = min(lower[2] - lower[0], upper[2] - upper[0])
        if narrower <= 0 or overlap < 0.4 * narrower:
            return False

    total_h = boxes[-1][3] - boxes[0][1]
    total_w = max(b[2] for b in boxes) - min(b[0] for b in boxes)
    if total_w <= 0 or total_h <= 0:
        return False
    if not 0.9 <= total_w / total_h <= 9.0:
        return False
    widest = max(b[2] - b[0] for b in boxes)
    narrowest = min(b[2] - b[0] for b in boxes)
    return narrowest >= 0.45 * widest
