"""Decide whether a candidate answer equals a reference answer, and turn that into a reward."""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from fractions import Fraction

from .algebra import MathError, Unsupported, proportional
from .extract import extract
from .parser import ParseError, approx, exact, normalise, parse, variables

EXACT, NUMERIC, ROUNDED, STRING = ("equivalent", "equivalent_numeric", "equivalent_rounded",
                                   "equivalent_string")
NO, AMBIGUOUS, NO_ANSWER, UNPARSEABLE, UNVERIFIABLE, BAD_REFERENCE = (
    "not_equivalent", "ambiguous", "no_answer", "unparseable", "unverifiable", "bad_reference")
_ACCEPT = (EXACT, STRING, ROUNDED, NUMERIC)          # weakest evidence last


@dataclass(frozen=True)
class Policy:
    """What counts as correct. The defaults are the strict choices.

    percent           'either': '50%' matches a reference of 50 or of 0.5. 'strict': only 0.5.
    min_sig_figs      None: decimals must be exact. N: a decimal with at least N significant
                      figures is accepted if it is the reference correctly rounded.
    multiple_answers  'reject': several different final answers score 0. 'last': use the last.
    allow_numeric     compare by sampling when the exact engine cannot handle an expression
                      (sin, log, variable exponents). Off means such answers are unverifiable.
    """
    percent: str = "either"
    min_sig_figs: int | None = None
    multiple_answers: str = "reject"
    allow_numeric: bool = True


@dataclass(frozen=True)
class Verdict:
    reward: float
    status: str
    detail: str = ""
    extracted: str | None = None

    @property
    def correct(self) -> bool:
        return self.reward == 1.0


# --------------------------------------------------------------------------- scalars
_DECIMAL = re.compile(r"-?(?:\d+\.\d*|\.\d+|\d+)")
_THOUSANDS = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?")
_INF = {"inf": "inf", "+inf": "inf", "-inf": "-inf"}


def _rounded(cand: str, ref_tree, policy: Policy) -> bool:
    if policy.min_sig_figs is None or not _DECIMAL.fullmatch(cand) or variables(ref_tree):
        return False
    digits = cand.lstrip("-").replace(".", "").lstrip("0")
    if len(digits) < policy.min_sig_figs:
        return False
    places = len(cand.split(".")[1]) if "." in cand else 0
    half = Fraction(1, 2 * 10 ** places)
    try:
        q = exact(ref_tree).rational()
    except (Unsupported, MathError):
        q = None
    if q is not None:
        return abs(Fraction(cand) - q) <= half
    try:
        return abs(float(cand) - approx(ref_tree, {})) <= float(half) * (1 + 1e-9)
    except (ValueError, ZeroDivisionError, OverflowError):
        return False


def _numeric(a, b) -> str:
    names, rng, valid = sorted(variables(a) | variables(b)), random.Random(0), 0
    for _ in range(8):
        env = {v: rng.uniform(0.5, 2.5) for v in names}
        try:
            fa, fb = approx(a, env), approx(b, env)
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        if not math.isclose(fa, fb, rel_tol=1e-9, abs_tol=1e-12):
            return NO
        valid += 1
    return NUMERIC if valid >= 3 else UNVERIFIABLE


def _expr(cand: str, ref: str, policy: Policy) -> str:
    """Compare two expressions that contain no '=' and no top-level comma."""
    ck, rk = cand.replace(" ", ""), ref.replace(" ", "")
    if ck in _INF or rk in _INF:
        return EXACT if _INF.get(ck) == _INF.get(rk) else NO
    try:
        rt = parse(ref, normalised=True)
    except ParseError:
        return STRING if cand.replace(" ", "") == ref.replace(" ", "") else UNPARSEABLE
    try:
        ct = parse(cand, normalised=True)
    except ParseError:
        return UNPARSEABLE
    try:
        rv = exact(rt)
    except MathError:
        return BAD_REFERENCE
    except Unsupported:
        rv = None
    try:
        cv = exact(ct)
    except MathError:
        return NO
    except Unsupported:
        cv = None
    if rv is not None and cv is not None:
        if cv == rv:
            return EXACT
        return ROUNDED if _rounded(cand, rt, policy) else NO
    if _rounded(cand, rt, policy):
        return ROUNDED
    return _numeric(ct, rt) if policy.allow_numeric else UNVERIFIABLE


def _side(text: str):
    return exact(parse(text, normalised=True))


def _scalar(cand: str, ref: str, policy: Policy) -> str:
    cand, ref = cand.strip(), ref.strip()
    cparts, rparts = cand.split("="), ref.split("=")
    if len(cparts) > 2 or len(rparts) > 2:
        return STRING if cand.replace(" ", "") == ref.replace(" ", "") else UNPARSEABLE
    if len(cparts) == 2 and len(rparts) == 2:        # two equations: same up to a constant factor
        try:
            a = _side(cparts[0]) - _side(cparts[1])
            b = _side(rparts[0]) - _side(rparts[1])
            return EXACT if proportional(a, b) else NO
        except (ParseError, Unsupported, MathError):
            return STRING if cand.replace(" ", "") == ref.replace(" ", "") else UNPARSEABLE
    if len(cparts) == 2:                             # 'x = 5' against '5'
        if not re.fullmatch(r"[A-Za-z]", cparts[0].strip()):
            return NO
        cand = cparts[1].strip()
    if len(rparts) == 2:
        if not re.fullmatch(r"[A-Za-z]", rparts[0].strip()):
            return BAD_REFERENCE
        ref = rparts[1].strip()
    tries = [(cand, ref)]
    if policy.percent == "either" and cand.endswith("%") != ref.endswith("%"):
        tries.append((cand.rstrip("%").strip(), ref.rstrip("%").strip()))
    results = [_expr(c, r, policy) for c, r in tries]
    return min(results, key=lambda s: _ACCEPT.index(s) if s in _ACCEPT else 99)


# --------------------------------------------------------------------------- structure
_OPEN, _CLOSE = "([{", ")]}"


def _split(s: str, sep: str) -> list:
    parts, depth, cur, i = [], 0, [], 0
    while i < len(s):
        ch = s[i]
        depth += (ch in _OPEN) - (ch in _CLOSE)
        if depth == 0 and s.startswith(sep, i):
            parts.append("".join(cur))
            cur, i = [], i + len(sep)
            continue
        cur.append(ch)
        i += 1
    parts.append("".join(cur))
    return [p.strip() for p in parts]


def _wraps(s: str) -> bool:
    """True if s starts with a bracket whose partner is the last character."""
    if len(s) < 2 or s[0] not in _OPEN or s[-1] not in _CLOSE:
        return False
    depth = 0
    for i, ch in enumerate(s):
        depth += (ch in _OPEN) - (ch in _CLOSE)
        if depth == 0:
            return i == len(s) - 1
    return False


def _structure(s: str):
    s = s.strip()
    if _THOUSANDS.fullmatch(s):
        return ("scalar", s.replace(",", ""))
    pieces = _split(s, " U ")
    if len(pieces) > 1:
        return ("bag", "union", [_structure(p) for p in pieces])
    if _wraps(s):
        items = _split(s[1:-1], ",")
        if len(items) > 1:
            if s[0] == "{" and s[-1] == "}":
                return ("bag", "set", [_structure(i) for i in items])
            return ("seq", s[0] + s[-1], [_structure(i) for i in items])
        if s[0] != "[":
            return _structure(s[1:-1])               # plain grouping
        return ("seq", "[]", [_structure(items[0])])
    items = _split(s, ",")
    if len(items) > 1:
        return ("bag", "set", [_structure(i) for i in items])   # '1, 2' is an unordered list
    return ("scalar", s)


def _same(a, b, policy: Policy, seen: list) -> bool:
    """Structural equivalence. Appends the status of every scalar comparison to ``seen``."""
    if a[0] != b[0]:
        seen.append(NO)
        return False
    if a[0] == "scalar":
        status = _scalar(a[1], b[1], policy)
        seen.append(status)
        return status in _ACCEPT
    if a[1] != b[1]:
        seen.append(NO)
        return False
    if a[0] == "seq":
        return len(a[2]) == len(b[2]) and all(_same(x, y, policy, seen) for x, y in zip(a[2], b[2]))

    def distinct(items):
        out = []
        for it in items:
            if not any(_same(it, o, policy, []) for o in out):
                out.append(it)
        return out
    xs, ys = distinct(a[2]), distinct(b[2])
    if len(xs) != len(ys):
        seen.append(NO)
        return False
    for x in xs:
        local: list = []
        match = next((y for y in ys if _same(x, y, policy, local := [])), None)
        if match is None:
            seen.append(NO)
            return False
        seen.extend(local)
        ys.remove(match)
    return True


def _prepare(text: str) -> str:
    text = re.sub(r"\\text\s*\{\s*(?:or|and)\s*\}", ",", text)
    text = normalise(text)
    text = re.sub(r"(?<![A-Za-z])(?:or|and)(?![A-Za-z])", ",", text)
    return re.sub(r"\s*,\s*,\s*", ", ", text)


def equivalent(candidate: str, reference: str, policy: Policy = Policy()) -> Verdict:
    """Compare two bare answers (no surrounding prose)."""
    try:
        ref = _structure(_prepare(reference))
    except ParseError as ex:                         # unreadable reference: literal match only
        same = candidate.replace(" ", "") == reference.replace(" ", "")
        return Verdict(float(same), STRING if same else BAD_REFERENCE, str(ex), candidate)
    try:
        cand = _structure(_prepare(candidate))
    except ParseError as ex:
        same = candidate.replace(" ", "") == reference.replace(" ", "")
        return Verdict(float(same), STRING if same else UNPARSEABLE, str(ex), candidate)
    seen: list = []
    try:
        ok = _same(cand, ref, policy, seen)
    except RecursionError:
        return Verdict(0.0, UNPARSEABLE, "nested too deeply", candidate)
    if ok:
        status = max(seen, key=_ACCEPT.index) if seen else EXACT
        return Verdict(1.0, status, "", candidate)
    bad = [s for s in seen if s not in _ACCEPT]
    status = next((s for s in (BAD_REFERENCE, UNVERIFIABLE, UNPARSEABLE) if s in bad), NO)
    return Verdict(0.0, status, "", candidate)


def verify(response: str, reference: str, policy: Policy = Policy()) -> Verdict:
    """Extract the final answer from a model response and score it: reward 1.0 or 0.0."""
    found = extract(response)
    if not found:
        return Verdict(0.0, NO_ANSWER, "no final answer marker found")
    if len(found) > 1 and policy.multiple_answers == "reject":
        first = found[0]
        for other in found[1:]:
            if not equivalent(other, first, policy).correct:
                return Verdict(0.0, AMBIGUOUS, f"conflicting final answers: {first!r} and {other!r}",
                               first)
    return equivalent(found[-1], reference, policy)
