"""Exact arithmetic on rational functions with square roots.

A value is a ratio of two polynomials. Coefficients are ``Fraction``. The
variables are ordinary symbols (x, y, pi) plus one symbol per prime under a
square root: sqrt(12) is stored as 2*r3 and r3*r3 is reduced to 3 during
multiplication. Products of distinct prime roots are linearly independent
over the rationals, so every value has one representation per denominator and
``a/b == c/d`` can be decided exactly as ``a*d == b*c``. No floating point,
no sampling.
"""
from __future__ import annotations

from fractions import Fraction

MAX_TERMS = 4000
MAX_POWER = 64


class Unsupported(Exception):
    """The expression is valid but outside what the exact engine handles."""


class MathError(Exception):
    """The expression is not a valid value (for example a division by zero)."""


def _root(name: str):
    return int(name[1:]) if name.startswith("√") else None


class Poly:
    __slots__ = ("t",)

    def __init__(self, terms=None):
        self.t = {m: c for m, c in (terms or {}).items() if c}

    @staticmethod
    def const(c) -> "Poly":
        return Poly({(): Fraction(c)})

    @staticmethod
    def var(name: str) -> "Poly":
        return Poly({((name, 1),): Fraction(1)})

    def __add__(self, o):
        t = dict(self.t)
        for m, c in o.t.items():
            t[m] = t.get(m, 0) + c
        return Poly(t)

    def __neg__(self):
        return Poly({m: -c for m, c in self.t.items()})

    def __sub__(self, o):
        return self + (-o)

    def __mul__(self, o):
        if len(self.t) * len(o.t) > MAX_TERMS * 4:
            raise Unsupported("expression too large to expand")
        t: dict = {}
        for m1, c1 in self.t.items():
            for m2, c2 in o.t.items():
                exps = dict(m1)
                for v, e in m2:
                    exps[v] = exps.get(v, 0) + e
                c = c1 * c2
                for v in [v for v in exps if _root(v)]:
                    c *= _root(v) ** (exps[v] // 2)          # r_p * r_p = p
                    exps[v] %= 2
                m = tuple(sorted((v, e) for v, e in exps.items() if e))
                t[m] = t.get(m, 0) + c
        if len(t) > MAX_TERMS:
            raise Unsupported("expression too large to expand")
        return Poly(t)

    def scale(self, c):
        return Poly({m: k * c for m, k in self.t.items()})

    def is_zero(self) -> bool:
        return not self.t

    def constant(self):
        """The value as a Fraction if this is a rational constant, else None."""
        if not self.t:
            return Fraction(0)
        if set(self.t) == {()}:
            return self.t[()]
        return None

    def __eq__(self, o):
        return isinstance(o, Poly) and self.t == o.t

    def __hash__(self):
        return hash(frozenset(self.t.items()))

    def symbols(self) -> set:
        return {v for m in self.t for v, _ in m}


ONE, ZERO = Poly.const(1), Poly()


class Ratio:
    """num / den with den != 0. Not reduced: compare with ``==``, not by fields."""
    __slots__ = ("num", "den")

    def __init__(self, num: Poly, den: Poly = ONE):
        if den.is_zero():
            raise MathError("division by zero")
        self.num, self.den = num, den

    @staticmethod
    def const(c) -> "Ratio":
        return Ratio(Poly.const(c))

    def __add__(self, o):
        if self.den == o.den:
            return Ratio(self.num + o.num, self.den)
        return Ratio(self.num * o.den + o.num * self.den, self.den * o.den)

    def __neg__(self):
        return Ratio(-self.num, self.den)

    def __sub__(self, o):
        return self + (-o)

    def __mul__(self, o):
        return Ratio(self.num * o.num, self.den * o.den)

    def __truediv__(self, o):
        if o.num.is_zero():
            raise MathError("division by zero")
        return Ratio(self.num * o.den, self.den * o.num)

    def __pow__(self, n: int):
        if abs(n) > MAX_POWER:
            raise Unsupported("exponent too large to expand")
        base = self if n >= 0 else Ratio.const(1) / self
        out = Ratio.const(1)
        for _ in range(abs(n)):
            out = out * base
        return out

    def __eq__(self, o):
        return isinstance(o, Ratio) and self.num * o.den == o.num * self.den

    def __hash__(self):                       # equal values need not hash equal: forbid hashing
        raise TypeError("Ratio is not hashable")

    def is_zero(self) -> bool:
        return self.num.is_zero()

    def rational(self):
        """The value as a Fraction if it is a rational number, else None."""
        n, d = self.num.constant(), self.den.constant()
        if n is not None and d is not None:
            return n / d
        if d is not None:                     # constant denominator, non-constant numerator
            return None
        # a root may sit in the denominator of a rational value, e.g. r2 / r2
        for m, c in self.den.t.items():
            k = self.num.t.get(m, 0) / c
            return k if self.num == self.den.scale(k) else None

    def symbols(self) -> set:
        return self.num.symbols() | self.den.symbols()


def proportional(a: Ratio, b: Ratio) -> bool:
    """True if a == k*b for a nonzero rational k (or both are zero)."""
    if a.is_zero() or b.is_zero():
        return a.is_zero() and b.is_zero()
    left, right = a.num * b.den, b.num * a.den
    m, c = next(iter(right.t.items()))
    k = left.t.get(m, 0) / c
    return k != 0 and left == right.scale(k)


def sqrt_const(q: Fraction) -> Ratio:
    """Exact square root of a non-negative rational, as a rational times prime roots."""
    if q < 0:
        raise Unsupported("square root of a negative number")
    if q == 0:
        return Ratio.const(0)
    n, d = q.numerator * q.denominator, q.denominator         # sqrt(a/b) = sqrt(a*b)/b
    out, p, outside = Poly.const(1), 2, 1
    while p * p <= n:
        e = 0
        while n % p == 0:
            n //= p
            e += 1
        outside *= p ** (e // 2)
        if e % 2:
            out = out * Poly.var(f"√{p}")
        p += 1
        if p > 10 ** 6:
            raise Unsupported("radicand too large to factor")
    if n > 1:
        out = out * Poly.var(f"√{n}")
    return Ratio(out.scale(Fraction(outside, d)))
