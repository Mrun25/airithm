"""The engine: frames in, a solved equation out.

One frame at a time:
  fingertip + pen state -> ink canvas -> symbol groups -> glyphs ->
  classifier labels -> expression -> safe evaluation -> display state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .canvas import InkCanvas
from .expr import ExpressionError, format_number, solve, tokens_from_labels
from .glyph import group_to_patch
from .model import GlyphModel
from .segments import SymbolGroup, group_strokes, is_equals
from .tracking import HandSample


@dataclass
class SymbolRead:
    group: SymbolGroup
    label: str
    confidence: float
    runner_up: str
    low_confidence: bool


@dataclass
class EngineState:
    symbols: List[SymbolRead] = field(default_factory=list)
    tokens: List[str] = field(default_factory=list)
    expression: str = ""
    answer: Optional[str] = None
    error: Optional[str] = None
    warning: Optional[str] = None
    solved: bool = False
    pen_down: bool = False
    tip: Optional[Tuple[float, float]] = None


def _display(tokens: Sequence[str]) -> str:
    return "".join("*" if t == "*" else t for t in tokens).replace("*", "×")


class Engine:
    def __init__(self, model: GlyphModel, width: int, height: int, thickness: int = 9,
                 gap_ratio: float = 0.24, absorb_ratio: float = 0.0,
                 confidence_threshold: float = 0.45,
                 smoothing: float = 0.55, min_stroke_length: float = 16.0):
        self.model = model
        self.width, self.height = width, height
        self.canvas = InkCanvas(width, height, thickness=thickness, min_stroke_length=min_stroke_length)
        self.gap_ratio = gap_ratio
        self.absorb_ratio = absorb_ratio
        self.confidence_threshold = confidence_threshold
        self.smoothing = smoothing
        self.state = EngineState()
        self._smoothed: Optional[Tuple[float, float]] = None
        self._cache_key: Optional[Tuple[int, int]] = None
        self._frozen = False          # a solved equation stays on screen
        self.evaluations = 0

    # ------------------------------------------------------------------
    def _smooth(self, tip: Tuple[float, float]) -> Tuple[float, float]:
        if self._smoothed is None:
            self._smoothed = tip
        else:
            a = self.smoothing
            self._smoothed = (a * tip[0] + (1 - a) * self._smoothed[0],
                              a * tip[1] + (1 - a) * self._smoothed[1])
        return self._smoothed

    def reset(self) -> None:
        self.canvas.clear()
        self.state = EngineState()
        self._cache_key = None
        self._frozen = False
        self._smoothed = None

    # ------------------------------------------------------------------
    def step(self, frame: np.ndarray, sample: HandSample) -> EngineState:
        raw = sample.tip
        tip = None

        if raw is None:
            if self.canvas.drawing:
                self.canvas.pen_up()
                self._cache_key = None
            self._smoothed = None
        elif sample.pen_down:
            if self._frozen:
                self.reset()
            if not self.canvas.drawing:
                # a stroke always starts exactly where the fingertip is, never
                # blended with the tail of the previous one
                self._smoothed = raw
                self.canvas.pen_down(*raw)
                tip = raw
            else:
                tip = self._smooth(raw)
                self.canvas.pen_move(*tip)
        else:
            if self.canvas.drawing:
                self.canvas.pen_up()
                self._cache_key = None
            self._smoothed = raw
            tip = raw

        if self.canvas.drawing:
            self._cache_key = None
        key = (len(self.canvas.strokes), id(self.canvas.strokes[-1]) if self.canvas.strokes else 0)
        if key != self._cache_key:
            self._cache_key = key
            self._recompute()

        self.state.pen_down = bool(sample.pen_down and tip is not None)
        self.state.tip = tip
        return self.state

    # ------------------------------------------------------------------
    def _recompute(self) -> None:
        groups = group_strokes(self.canvas.strokes, self.gap_ratio, self.absorb_ratio)
        expr_groups = groups
        trigger = False
        if groups and is_equals(groups[-1]):
            # '=' is found from the strokes, not from the classifier: the
            # trigger for evaluation must not depend on a learned label
            expr_groups = groups[:-1]
            trigger = True

        patches = [group_to_patch(g.strokes) for g in expr_groups]
        preds = self.model.predict_batch(patches) if patches else []
        symbols = [SymbolRead(group=g, label=p.label, confidence=p.confidence,
                              runner_up=p.runner_up,
                              low_confidence=p.confidence < self.confidence_threshold)
                   for g, p in zip(expr_groups, preds)]
        tokens = tokens_from_labels([s.label for s in symbols]) if symbols else []

        state = EngineState(symbols=symbols, tokens=tokens, expression=_display(tokens))
        if trigger and tokens:
            try:
                value = solve(tokens)
                state.answer = format_number(value)
                state.solved = True
                self.evaluations += 1
                self._frozen = True
            except ExpressionError as exc:
                state.error = str(exc)
        elif trigger and not tokens:
            state.error = "nothing to evaluate"
        weak = [i + 1 for i, s in enumerate(symbols) if s.low_confidence]
        if state.answer is not None and weak:
            worst = min((symbols[i - 1] for i in weak), key=lambda s: s.confidence)
            state.warning = (f"symbol {weak[0]} read as '{worst.label}' at "
                             f"{worst.confidence:.0%} - answer may be wrong")
        self.state = state

    # ------------------------------------------------------------------
    def evaluate_now(self) -> EngineState:
        """Manual trigger (keyboard 'e') for a drawn expression without '='."""
        if not self.canvas.strokes:
            return self.state
        groups = group_strokes(self.canvas.strokes, self.gap_ratio, self.absorb_ratio)
        if groups and is_equals(groups[-1]):
            return self.state
        self._recompute()
        if self.state.tokens:
            try:
                self.state.answer = format_number(solve(self.state.tokens))
                self.state.solved = True
                self.evaluations += 1
                self._frozen = True
            except ExpressionError as exc:
                self.state.error = str(exc)
        return self.state
