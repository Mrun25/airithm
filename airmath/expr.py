"""Tokenizer, parser and evaluator for the small arithmetic language airmath
recognises.

Recognised labels are the ten digits plus '+', '-', '*'.  The parser is a
hand written recursive descent parser: recognised text is never handed to
eval(), so a misread symbol cannot execute anything.

Grammar
-------
expr    := term (('+' | '-') term)*
term    := factor (('*' | '/') factor)*
factor  := ('+' | '-')* primary
primary := NUMBER | '(' expr ')'
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, Union

DIGITS = "0123456789"
MULTIPLY_ALIASES = {"*", "×", "x", "X", "·"}
DIVIDE_ALIASES = {"/", "÷"}


class ExpressionError(ValueError):
    """Raised when recognised symbols do not form a valid expression."""


def normalize(token: str) -> str:
    """Map a classifier label onto a canonical token character."""
    t = token.strip()
    if t in MULTIPLY_ALIASES:
        return "*"
    if t in DIVIDE_ALIASES:
        return "/"
    if t == "−":  # unicode minus
        return "-"
    if t and all(c in DIGITS for c in t):
        return t
    if t in "+-*/()":
        return t
    raise ExpressionError(f"unknown symbol {token!r}")


def tokens_from_labels(labels: Iterable[str]) -> list[str]:
    """Turn per-symbol classifier labels into expression tokens.

    Consecutive digits are joined into one multi digit number, so the symbols
    '1' '2' read as the number 12.
    """
    out: list[str] = []
    for label in labels:
        tok = normalize(label)
        if tok[0] in DIGITS and out and out[-1][-1] in DIGITS:
            out[-1] += tok
        else:
            out.append(tok)
    return out


def tokenize(text: str) -> list[str]:
    """Split a string such as '12+3' into ['12', '+', '3']."""
    tokens: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch in DIGITS:
            j = i
            while j < len(text) and text[j] in DIGITS:
                j += 1
            tokens.append(text[i:j])
            i = j
        elif ch == ".":
            raise ExpressionError("decimal points are not supported")
        else:
            tokens.append(normalize(ch))
            i += 1
    return tokens


@dataclass(frozen=True)
class Number:
    value: float


@dataclass(frozen=True)
class Unary:
    op: str
    operand: "Node"


@dataclass(frozen=True)
class Binary:
    op: str
    left: "Node"
    right: "Node"


Node = Union[Number, Unary, Binary]


class _Parser:
    def __init__(self, tokens: Sequence[str]):
        self.tokens = list(tokens)
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> str:
        tok = self.peek()
        if tok is None:
            raise ExpressionError("expression ends too early")
        self.pos += 1
        return tok

    def parse(self) -> Node:
        if not self.tokens:
            raise ExpressionError("nothing to evaluate")
        node = self.expr()
        if self.peek() is not None:
            raise ExpressionError(f"unexpected {self.peek()!r}")
        return node

    def expr(self) -> Node:
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            node = Binary(op, node, self.term())
        return node

    def term(self) -> Node:
        node = self.factor()
        while self.peek() in ("*", "/"):
            op = self.take()
            node = Binary(op, node, self.factor())
        return node

    def factor(self) -> Node:
        tok = self.peek()
        if tok in ("+", "-"):
            self.take()
            return Unary(tok, self.factor())
        return self.primary()

    def primary(self) -> Node:
        tok = self.take()
        if tok == "(":
            node = self.expr()
            if self.take() != ")":
                raise ExpressionError("missing closing bracket")
            return node
        if tok[0] in DIGITS:
            return Number(float(tok))
        raise ExpressionError(f"unexpected {tok!r}")


def parse(tokens: Sequence[str]) -> Node:
    return _Parser(tokens).parse()


def evaluate(node: Node) -> float:
    if isinstance(node, Number):
        return node.value
    if isinstance(node, Unary):
        val = evaluate(node.operand)
        return val if node.op == "+" else -val
    if isinstance(node, Binary):
        left = evaluate(node.left)
        right = evaluate(node.right)
        if node.op == "+":
            return left + right
        if node.op == "-":
            return left - right
        if node.op == "*":
            return left * right
        if node.op == "/":
            if right == 0:
                raise ExpressionError("division by zero")
            return left / right
    raise ExpressionError("bad expression tree")


def format_number(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.6g}"


def solve(tokens: Sequence[str]) -> float:
    """Parse and evaluate a token list, raising ExpressionError on bad input."""
    if not tokens:
        raise ExpressionError("nothing to evaluate")
    return evaluate(parse(tokens_from_labels(tokens)))


def solve_text(text: str) -> float:
    return solve(tokenize(text))
