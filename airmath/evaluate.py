"""Measure the pipeline on stroke input, end to end.

Every number here comes from running the real engine: strokes are drawn onto
the canvas through the same code path a fingertip uses, segmented, classified
and evaluated.  The strokes are simulated (see simulate.py) because there is
no camera in this environment and no public corpus of air-written arithmetic.
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from . import dataset, simulate
from .expr import ExpressionError, format_number, solve, tokens_from_labels
from .model import GlyphModel
from .pipeline import Engine
from .segments import group_strokes, is_equals
from .tracking import ScriptedSource

WIDTH, HEIGHT = 1280, 720


@dataclass
class SymbolScore:
    truth: str
    predicted: str
    confidence: float
    correct: bool


@dataclass
class Case:
    tokens: List[str]
    expression: str
    answer: str | None
    truth_answer: str
    groups: int
    expected_groups: int
    symbols: List[SymbolScore] = field(default_factory=list)
    error: str | None = None

    @property
    def expression_correct(self) -> bool:
        body = [t for t in self.tokens if t != "="]
        display = "".join("×" if t == "*" else t for t in body)
        return self.expression == display

    @property
    def answer_correct(self) -> bool:
        return self.answer == self.truth_answer


def run_case(model: GlyphModel, tokens: Sequence[str], pool, rng, gap_ratio: float = 0.24,
             absorb_ratio: float = 0.0) -> Case:
    strokes = simulate.equation(list(tokens), WIDTH, HEIGHT, rng, pool)
    engine = Engine(model, WIDTH, HEIGHT, gap_ratio=gap_ratio, absorb_ratio=absorb_ratio)
    state = None
    for frame, sample in ScriptedSource(strokes, size=(WIDTH, HEIGHT)):
        state = engine.step(frame, sample)
    groups = group_strokes(engine.canvas.strokes, engine.gap_ratio, engine.absorb_ratio)
    truth_tokens = list(tokens)
    if truth_tokens and truth_tokens[-1] == "=":
        truth_tokens = truth_tokens[:-1]
    try:
        truth_answer = format_number(solve(tokens_from_labels(truth_tokens)))
    except ExpressionError:
        truth_answer = "invalid"
    scores = []
    if len(state.symbols) == len(truth_tokens):
        for sym, truth in zip(state.symbols, truth_tokens):
            scores.append(SymbolScore(truth=truth, predicted=sym.label,
                                      confidence=sym.confidence, correct=sym.label == truth))
    return Case(tokens=list(tokens), expression=state.expression, answer=state.answer,
                truth_answer=truth_answer, groups=len(groups),
                expected_groups=len(tokens), symbols=scores, error=state.error)


def random_expression(rng, max_terms: int = 2) -> List[str]:
    terms = int(rng.integers(1, max_terms + 1))
    tokens: List[str] = []
    for i in range(terms):
        digits = int(rng.integers(1, 3))
        for _ in range(digits):
            tokens.append(str(int(rng.integers(0, 10))))
        if i < terms - 1:
            tokens.append(str(rng.choice(["+", "-", "*"])))
    return tokens + ["="]


def run(n_cases: int = 120, seed: int = 4242, mnist_dir: str = "data/mnist",
        model_path: str = "models/glyph_model.pkl", gap_ratio: float = 0.24,
        absorb_ratio: float = 0.0) -> dict:
    Xtr, ytr, Xte, yte = dataset.load_mnist(mnist_dir)
    pool = simulate.digit_pool(Xte, yte, per_class=60, rng=np.random.default_rng(seed + 1))
    model = GlyphModel.load(model_path)
    rng = np.random.default_rng(seed)

    cases: List[Case] = []
    for _ in range(n_cases):
        tokens = random_expression(rng)
        cases.append(run_case(model, tokens, pool, rng, gap_ratio, absorb_ratio))

    symbol_scores = [s for c in cases for s in c.symbols]
    per_class_total = Counter(s.truth for s in symbol_scores)
    per_class_correct = Counter(s.truth for s in symbol_scores if s.correct)
    confusions = Counter((s.truth, s.predicted) for s in symbol_scores if not s.correct)

    result = {
        "cases": n_cases,
        "seed": seed,
        "gap_ratio": gap_ratio,
        "absorb_ratio": absorb_ratio,
        "expression_accuracy": round(sum(c.expression_correct for c in cases) / n_cases, 4),
        "answer_accuracy": round(sum(c.answer_correct for c in cases) / n_cases, 4),
        "segmentation_accuracy": round(sum(c.groups == c.expected_groups for c in cases) / n_cases, 4),
        "symbols_scored": len(symbol_scores),
        "symbol_accuracy": round(sum(s.correct for s in symbol_scores) / max(1, len(symbol_scores)), 4),
        "per_class": {k: {"n": per_class_total[k],
                          "accuracy": round(per_class_correct[k] / per_class_total[k], 3)}
                      for k in sorted(per_class_total)},
        "top_confusions": [{"truth": a, "predicted": b, "count": n}
                           for (a, b), n in confusions.most_common(10)],
        "failures": [{"tokens": "".join(c.tokens), "read": c.expression, "answer": c.answer,
                      "truth_answer": c.truth_answer, "groups": c.groups,
                      "expected_groups": c.expected_groups, "error": c.error}
                     for c in cases if not c.answer_correct][:15],
    }
    return result


def main(n_cases: int = 120, out: str = "eval/results.json") -> dict:
    result = run(n_cases)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "failures"}, indent=2))
    print("first failures:")
    for f in result["failures"][:8]:
        print("  ", f)
    return result


if __name__ == "__main__":
    main()
