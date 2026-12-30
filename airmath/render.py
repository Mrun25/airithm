"""Drawing the overlay: ink, per-symbol labels, expression and answer."""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from .pipeline import EngineState
from .tracking import HandSample

GREEN = (110, 235, 130)
AMBER = (60, 190, 255)
WHITE = (245, 245, 245)
GREY = (150, 150, 150)
RED = (80, 90, 240)
PANEL = (28, 28, 32)


def _text(frame, text, org, scale, colour, thickness=2, shadow=True):
    if shadow:
        cv2.putText(frame, text, (org[0] + 2, org[1] + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)


def compose(frame: np.ndarray, engine, state: EngineState, sample: HandSample,
            footer: str = "") -> np.ndarray:
    out = frame.copy()
    out = cv2.addWeighted(out, 0.55, np.zeros_like(out), 0.0, 0)   # dim the scene
    engine.canvas.overlay(out, alpha=0.95)

    s = out.shape[0] / 720.0
    # fingertip marker
    if state.tip is not None:
        colour = GREEN if state.pen_down else GREY
        cv2.circle(out, (int(state.tip[0]), int(state.tip[1])), int(13 * s), colour, max(1, int(2 * s)),
                   lineType=cv2.LINE_AA)

    # per symbol labels
    for i, sym in enumerate(state.symbols, start=1):
        x0, y0, x1, y1 = sym.group.bbox
        colour = AMBER if sym.low_confidence else GREEN
        cv2.rectangle(out, (int(x0) - 4, int(y0) - 4), (int(x1) + 4, int(y1) + 4), colour,
                      max(1, int(1.5 * s)), lineType=cv2.LINE_AA)
        label = f"{sym.label} {sym.confidence:.0%}"
        _text(out, label, (int(x0), max(18, int(y0) - 10)), 0.6 * s, colour, max(1, int(2 * s)))

    # bottom panel
    h = int(112 * s)
    panel = out.copy()
    cv2.rectangle(panel, (0, out.shape[0] - h), (out.shape[1], out.shape[0]), PANEL, -1)
    out = cv2.addWeighted(panel, 0.85, out, 0.15, 0)

    y_base = out.shape[0] - int(34 * s)
    expr = state.expression or "write with your fingertip"
    _text(out, expr, (int(28 * s), y_base), 1.25 * s, WHITE if state.expression else GREY,
          max(1, int(2 * s)))

    if state.answer is not None:
        _text(out, f"= {state.answer}", (int(out.shape[1] * 0.55), y_base), 1.6 * s, GREEN,
              max(2, int(3 * s)))
    elif state.error:
        _text(out, state.error, (int(out.shape[1] * 0.55), y_base), 0.85 * s, RED,
              max(1, int(2 * s)))

    if state.warning:
        _text(out, state.warning, (int(28 * s), out.shape[0] - int(76 * s)), 0.62 * s, AMBER,
              max(1, int(1.6 * s)))
    if footer:
        _text(out, footer, (int(28 * s), int(30 * s)), 0.6 * s, GREY, max(1, int(1.5 * s)), shadow=False)
    return out


def answer_card(frame: np.ndarray, state: EngineState) -> np.ndarray:
    """A clean full-frame card of the solved equation, for stills and thumbnails."""
    h, w = frame.shape[:2]
    card = np.full((h, w, 3), 18, np.uint8)
    s = h / 720.0
    if state.expression:
        _text(card, state.expression, (int(60 * s), int(h * 0.42)), 2.4 * s, WHITE, max(2, int(4 * s)))
    if state.answer is not None:
        _text(card, "= " + state.answer, (int(60 * s), int(h * 0.62)), 3.0 * s, GREEN, max(2, int(5 * s)))
    return card
