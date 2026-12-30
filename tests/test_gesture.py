import numpy as np

from airmath.tracking import HandTracker


def _landmarks(index_ratio: float) -> np.ndarray:
    lm = np.zeros((21, 3), dtype=np.float64)
    lm[0] = (0.0, 0.0, 0.0)          # wrist
    lm[6] = (0.0, 1.0, 0.0)          # index pip, one unit from the wrist
    lm[8] = (0.0, -index_ratio, 0.0)  # index tip
    lm[9] = (0.0, 1.2, 0.0)          # middle mcp, the hand scale
    lm[4] = (0.2, -index_ratio, 0.0)  # thumb tip
    return lm


def _tracker(gesture="index"):
    tracker = object.__new__(HandTracker)
    tracker.gesture = gesture
    tracker.index_on, tracker.index_off = 1.10, 0.95
    tracker.pinch_on, tracker.pinch_off = 0.34, 0.46
    tracker._down = False
    return tracker


def test_index_ratio_is_measured_against_the_middle_joint():
    assert HandTracker.index_ratio(_landmarks(1.5)) == 1.5


def test_pen_down_needs_an_extended_finger():
    tracker = _tracker()
    assert tracker._pen_state(_landmarks(1.4)) is True


def test_pen_stays_up_for_a_closed_fist():
    tracker = _tracker()
    assert tracker._pen_state(_landmarks(0.6)) is False


def test_hysteresis_stops_chatter():
    tracker = _tracker()
    assert tracker._pen_state(_landmarks(1.4)) is True
    # a small dip does not lift the pen, a large one does
    assert tracker._pen_state(_landmarks(1.0)) is True
    assert tracker._pen_state(_landmarks(0.8)) is False
