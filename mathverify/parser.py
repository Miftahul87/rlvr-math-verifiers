"""Turn plain-text or LaTeX maths into a syntax tree, and evaluate the tree.

Two evaluators share one tree: ``exact`` returns a ``Ratio`` and raises
``Unsupported`` for things like sin(x) or 2^x, and ``approx`` returns a float
for a given assignment of the variables.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction

from .algebra import MathError, Poly, Ratio, Unsupported, sqrt_const

FUNCS = {"sqrt", "sin", "cos", "tan", "ln", "log", "exp", "abs"}
CONSTS = {"pi"}
MAX_LEN = 2000


class ParseError(Exception):
    pass


# --------------------------------------------------------------------------- LaTeX
def _group(s: str, i: int) -> tuple:
    """The argument starting at s[i]: a {...} group or a single character."""
    if i >= len(s):
        raise ParseError("missing argument")
    if s[i] != "{":
        return s[i], i + 1
    depth = 0
    for j in range(i, len(s)):
        depth += (s[j] == "{") - (s[j] == "}")
        if depth == 0:
            return s[i + 1:j], j + 1
    raise ParseError("unbalanced braces")


def _expand(s: str, macro: str, build) -> str:
    """Rewrite every ``\\macro<args>`` using ``build(s, index_after_macro)``."""
    while True:
        i = s.find(macro)
        if i < 0:
            return s
        text, end = build(s, i + len(macro))
        s = s[:i] + text + s[end:]


def _frac(s, i):
    a, i = _group(s, i)
    b, i = _group(s, i)
    return f"(({a})/({b}))", i


def _sqrt(s, i):
    if s[i:i + 1] == "[":
        j = s.index("]", i)
        a, end = _group(s, j + 1)
        return f"(({a})^(1/({s[i + 1:j]})))", end
    a, end = _group(s, i)
    return f"sqrt({a})", end


def _drop(s, i):
    _, end = _group(s, i)
    return "", end


_PLAIN = [("\\left", ""), ("\\right", ""), ("\\displaystyle", ""), ("\\dfrac", "\\frac"),
          ("\\tfrac", "\\frac"), ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\:", ""),
          ("\\ ", " "), ("^\\circ", ""), ("^{\\circ}", ""), ("°", ""), ("\\%", "%"),
          ("\\cdot", "*"), ("\\times", "*"), ("\\div", "/"), ("\\pi", " pi "),
          ("\\infty", " inf "), ("\\cup", " U "), ("\\{", "\x01"), ("\\}", "\x02"),
          ("×", "*"), ("÷", "/"), ("−", "-"), ("–", "-"), ("π", " pi "), ("∞", " inf "),
          ("∪", " U "), ("²", "^2"), ("³", "^3"), ("**", "^"), ("\\$", ""), ("$", "")]


def normalise(s: str) -> str:
    """LaTeX and Unicode to the plain syntax the tokenizer reads."""
    if len(s) > MAX_LEN:
        raise ParseError("expression too long")
    s = s.strip()
    for a, b in (("\\(", ""), ("\\)", ""), ("\\[", ""), ("\\]", "")):
        s = s.replace(a, b)
    for a, b in _PLAIN:
        s = s.replace(a, b)
    for macro in ("\\text", "\\mathrm", "\\textbf", "\\mathbf", "\\mbox"):
        s = _expand(s, macro, _drop)
    s = re.sub(r"(\d)\s*\\frac\s*\{(\d+)\}\s*\{(\d+)\}", r"(\1+\2/\3)", s)   # mixed number
    s = re.sub(r"(?<![\d.])(\d+)\s+(\d+)/(\d+)(?![\d.])", r"(\1+\2/\3)", s)
    s = _expand(s, "\\frac", _frac)
    s = _expand(s, "\\sqrt", _sqrt)
    s = re.sub(r"√\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", s).replace("√", "sqrt")
    s = re.sub(r"\\(sin|cos|tan|ln|log|exp)\b", r" \1 ", s)
    if "\\" in s or "_" in s:
        raise ParseError("unsupported LaTeX command or subscript")
    s = s.strip()
    if s.startswith("{") and s.endswith("}"):       # a plain-text set such as {1, 2}
        depth, top_comma, closes_at_end = 0, False, True
        for i, ch in enumerate(s):
            depth += (ch in "{(") - (ch in "})")
            top_comma |= ch == "," and depth == 1
            closes_at_end &= depth > 0 or i == len(s) - 1
        if top_comma and closes_at_end:
            s = "\x01" + s[1:-1] + "\x02"
    s = s.replace("{", "(").replace("}", ")").replace("\x01", "{").replace("\x02", "}")
    return re.sub(r"\s+", " ", s).strip().rstrip(".").strip()


# --------------------------------------------------------------------------- parser
_TOKEN = re.compile(r"\s*(?:(\d+\.\d+|\.\d+|\d+)|([A-Za-z]+)|(.))")


def _tokens(s: str) -> list:
    out = []
    for num, word, sym in _TOKEN.findall(s):
        if num:
            out.append(("num", num))
        elif word:
            if word in FUNCS:
                out.append(("fn", word))
            elif word in CONSTS:
                out.append(("var", word))
            else:                                  # 'xy' means x*y
                out.extend(("var", ch) for ch in word)
        elif sym.strip():
            if sym not in "+-*/^()%|":
                raise ParseError(f"unexpected character {sym!r}")
            out.append((sym, sym))
    return out


class _Parser:
    def __init__(self, toks):
        self.toks, self.i = toks, 0

    def peek(self):
        return self.toks[self.i][0] if self.i < len(self.toks) else None

    def take(self, kind=None):
        if self.i >= len(self.toks) or (kind and self.toks[self.i][0] != kind):
            raise ParseError(f"expected {kind or 'more input'}")
        self.i += 1
        return self.toks[self.i - 1][1]

    def expr(self):
        node = self.term()
        while self.peek() in ("+", "-"):
            node = ("add" if self.take() == "+" else "sub", node, self.term())
        return node

    def term(self):
        node = self.unary()
        while True:
            k = self.peek()
            if k in ("*", "/"):
                node = ("mul" if self.take() == "*" else "div", node, self.unary())
            elif k in ("num", "var", "fn", "("):   # implicit multiplication: 2x, 3(x+1)
                node = ("mul", node, self.power())
            else:
                return node

    def unary(self):
        if self.peek() == "-":
            self.take()
            return ("neg", self.unary())
        if self.peek() == "+":
            self.take()
            return self.unary()
        return self.power()

    def power(self):
        node = self.atom()
        if self.peek() == "^":
            self.take()
            node = ("pow", node, self.unary())     # right associative, and 2^-1 works
        while self.peek() == "%":
            self.take()
            node = ("div", node, ("num", Fraction(100)))
        return node

    def atom(self):
        k = self.peek()
        if k == "num":
            return ("num", Fraction(self.take()))
        if k == "var":
            return ("var", self.take())
        if k == "fn":
            name = self.take()
            if self.peek() == "(":
                self.take()
                arg = self.expr()
                self.take(")")
            else:
                arg = self.unary()                 # sin x
            return ("fn", name, arg)
        if k == "(":
            self.take()
            node = self.expr()
            self.take(")")
            return node
        if k == "|":
            self.take()
            node = self.expr()
            self.take("|")
            return ("fn", "abs", node)
        raise ParseError("expected a number, a variable or '('")


def parse(text: str, normalised: bool = False) -> tuple:
    """Syntax tree for an expression. Raises ParseError."""
    try:
        p = _Parser(_tokens(text if normalised else normalise(text)))
        if not p.toks:
            raise ParseError("empty expression")
        node = p.expr()
        if p.i != len(p.toks):
            raise ParseError(f"unexpected {p.toks[p.i][1]!r}")
        return node
    except RecursionError:
        raise ParseError("expression nested too deeply") from None


# --------------------------------------------------------------------------- evaluation
def exact(node) -> Ratio:
    kind = node[0]
    if kind == "num":
        return Ratio.const(node[1])
    if kind == "var":
        return Ratio(Poly.var(node[1]))
    if kind == "neg":
        return -exact(node[1])
    if kind in ("add", "sub", "mul", "div"):
        a, b = exact(node[1]), exact(node[2])
        return a + b if kind == "add" else a - b if kind == "sub" else a * b if kind == "mul" else a / b
    if kind == "pow":
        base, e = exact(node[1]), exact(node[2]).rational()
        if e is None:
            raise Unsupported("non-constant exponent")
        if e.denominator == 1:
            if e < 0 and base.is_zero():
                raise MathError("division by zero")
            return base ** int(e)
        if e.denominator == 2:
            return _sqrt_of(base) ** int(e.numerator)
        raise Unsupported("fractional exponent other than 1/2")
    if kind == "fn":
        arg = exact(node[2])
        if node[1] == "sqrt":
            return _sqrt_of(arg)
        if node[1] == "abs" and arg.rational() is not None:
            return Ratio.const(abs(arg.rational()))
        raise Unsupported(f"function {node[1]}")
    raise ParseError(f"bad node {kind}")


def _sqrt_of(value: Ratio) -> Ratio:
    q = value.rational()
    if q is None:
        raise Unsupported("square root of a non-rational expression")
    return sqrt_const(q)


_MATH = {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan, "ln": math.log,
         "log": math.log10, "exp": math.exp, "abs": abs}


def approx(node, env: dict) -> float:
    """Float value. Raises ValueError/ZeroDivisionError/OverflowError outside the domain."""
    kind = node[0]
    if kind == "num":
        return float(node[1])
    if kind == "var":
        return math.pi if node[1] == "pi" else math.e if node[1] == "e" else env[node[1]]
    if kind == "neg":
        return -approx(node[1], env)
    if kind == "fn":
        return _MATH[node[1]](approx(node[2], env))
    a, b = approx(node[1], env), approx(node[2], env)
    if kind == "add":
        return a + b
    if kind == "sub":
        return a - b
    if kind == "mul":
        return a * b
    if kind == "div":
        return a / b
    out = a ** b
    if isinstance(out, complex):
        raise ValueError("complex result")
    return out


def variables(node) -> set:
    if node[0] == "var":
        return set() if node[1] in ("pi", "e") else {node[1]}
    return set().union(*(variables(c) for c in node[1:] if isinstance(c, tuple)))
