import pytest

from airmath.expr import (ExpressionError, format_number, solve, solve_text,
                          tokens_from_labels)


def test_adjacent_digits_become_one_number():
    assert tokens_from_labels(["1", "2", "+", "3"]) == ["12", "+", "3"]


def test_precedence():
    assert solve_text("2+3*4") == 14
    assert solve(["1", "2", "*", "3", "-", "4"]) == 32


def test_division_and_negatives():
    assert solve_text("8/2-10") == -6
    assert format_number(solve_text("7-9")) == "-2"


@pytest.mark.parametrize("bad", ["2+", "", "2 3 +", "2//3", "(", "2+*3"])
def test_malformed_expressions_raise(bad):
    with pytest.raises(ExpressionError):
        solve_text(bad)


def test_division_by_zero_is_an_error_not_a_crash():
    with pytest.raises(ExpressionError):
        solve_text("5/0")


def test_no_eval_of_recognised_text():
    with pytest.raises(ExpressionError):
        solve_text("__import__('os').system('true')")


def test_unknown_label_rejected():
    with pytest.raises(ExpressionError):
        tokens_from_labels(["2", "?", "3"])
