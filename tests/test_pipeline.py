import os

import numpy as np
import pytest

from airmath import simulate
from airmath.model import GlyphModel
from airmath.pipeline import Engine
from airmath.tracking import ScriptedSource

MODEL = "models/glyph_model.pkl"
pytestmark = pytest.mark.skipif(not os.path.exists(MODEL), reason="trained model not present")


def run_equation(equation: str, seed: int = 17):
    model = GlyphModel.load(MODEL)
    rng = np.random.default_rng(seed)
    strokes = simulate.equation(list(equation), 1280, 720, rng, None)
    engine = Engine(model, 1280, 720)
    state = engine.state
    for frame, sample in ScriptedSource(strokes, size=(1280, 720)):
        state = engine.step(frame, sample)
    return state, engine


@pytest.mark.parametrize("equation,expected", [("2+3=", "5"), ("7-4=", "3"), ("6*7=", "42")])
def test_equation_is_solved_from_strokes(equation, expected):
    state, engine = run_equation(equation)
    assert state.expression == equation[:-1].replace("*", "×")
    assert state.answer == expected
    assert state.error is None


def test_equals_triggers_and_freezes_the_equation():
    state, engine = run_equation("2+3=")
    assert state.solved is True
    assert engine.evaluations == 1


def test_strokes_survive_across_frames():
    _, engine = run_equation("2+3=")
    assert len(engine.canvas.strokes) >= 3


def test_drawing_again_starts_a_new_equation():
    model = GlyphModel.load(MODEL)
    engine = Engine(model, 1280, 720)
    rng = np.random.default_rng(5)
    for equation in ("2+3=", "1+1="):
        strokes = simulate.equation(list(equation), 1280, 720, rng, None)
        for frame, sample in ScriptedSource(strokes, size=(1280, 720)):
            state = engine.step(frame, sample)
    assert state.answer == "2"
