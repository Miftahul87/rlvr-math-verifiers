import random
import time
import unittest
from fractions import Fraction
from pathlib import Path

from mathverify import Policy, equivalent, extract, verify
from mathverify.__main__ import load_cases
from mathverify.algebra import Ratio, sqrt_const
from mathverify.parser import exact, parse

ROOT = Path(__file__).resolve().parent.parent


class TestLabelledCases(unittest.TestCase):
    def test_every_equivalence_case_is_judged_as_labelled(self):
        n = 0
        for expect, cand, ref, note, policy in load_cases(ROOT / "cases/equivalence.txt"):
            v = equivalent(cand, ref, policy)
            self.assertEqual(v.correct, expect == "Y", f"{cand!r} vs {ref!r} ({note}): {v.status}")
            n += 1
        self.assertGreater(n, 150)

    def test_every_response_case_gets_the_labelled_status(self):
        for line in (ROOT / "cases/responses.txt").read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                status, response, ref = [f.strip() for f in line.split("||")]
                v = verify(response.replace("\\n", "\n"), ref)
                self.assertEqual(v.status, status, response)
                self.assertEqual(v.reward, 1.0 if status.startswith("equivalent") else 0.0)

    def test_judgement_is_symmetric_for_bare_answers(self):
        for expect, cand, ref, note, policy in load_cases(ROOT / "cases/equivalence.txt"):
            if policy != Policy() or "=" in cand + ref or "%" in cand + ref:
                continue                      # rounding, name stripping and percent are one-way
            a, b = equivalent(cand, ref).correct, equivalent(ref, cand).correct
            self.assertEqual(a, b, f"{cand!r} vs {ref!r}")


# --------------------------------------------------------------------------- differential fuzz
def gen(rng, depth, names):
    """A random expression tree over the given variable names."""
    if depth == 0 or rng.random() < 0.25:
        if names and rng.random() < 0.45:
            return ("v", rng.choice(names))
        return ("n", Fraction(rng.randint(0, 9), rng.choice([1, 1, 1, 2, 4, 5])))
    op = rng.choice(["add", "sub", "mul", "mul", "div", "neg", "pow"])
    if op == "neg":
        return ("neg", gen(rng, depth - 1, names))
    if op == "pow":
        return ("pow", gen(rng, depth - 1, names), rng.randint(0, 3))
    return (op, gen(rng, depth - 1, names), gen(rng, depth - 1, names))


def ev(t, env):
    k = t[0]
    if k == "n":
        return t[1]
    if k == "v":
        return env[t[1]]
    if k == "neg":
        return -ev(t[1], env)
    if k == "pow":
        return ev(t[1], env) ** t[2]
    a, b = ev(t[1], env), ev(t[2], env)
    return a + b if k == "add" else a - b if k == "sub" else a * b if k == "mul" else a / b


def render(t, rng):
    """Text for a tree, choosing at random between equivalent notations."""
    k = t[0]
    if k == "n":
        q = t[1]
        if q.denominator == 1:
            return str(q.numerator)
        if rng.random() < 0.4 and q.denominator in (2, 4, 5):
            return str(float(q))
        return rng.choice([f"\\frac{{{q.numerator}}}{{{q.denominator}}}",
                           f"({q.numerator}/{q.denominator})"])
    if k == "v":
        return t[1]
    if k == "neg":
        return f"(-{render(t[1], rng)})"
    if k == "pow":
        return f"({render(t[1], rng)})^{rng.choice(['{%d}', '%d', '(%d)']) % t[2]}"
    a, b = render(t[1], rng), render(t[2], rng)
    if k == "div":
        return rng.choice([f"\\frac{{{a}}}{{{b}}}", f"(({a})/({b}))", f"\\dfrac{{{a}}}{{{b}}}"])
    if k == "mul":
        return rng.choice([f"({a})({b})", f"({a})*({b})", f"({a}) \\cdot ({b})",
                           f"\\left({a}\\right) \\times ({b})"])
    return f"({a} {'+' if k == 'add' else '-'} {b})"


def rewrite(t, rng):
    """A different tree with the same value."""
    k = t[0]
    if k in ("n", "v"):
        return rng.choice([t, ("add", t, ("n", Fraction(0))), ("neg", ("neg", t))])
    if k == "neg":
        return ("sub", ("n", Fraction(0)), rewrite(t[1], rng))
    if k == "pow":
        out = ("n", Fraction(1))
        for _ in range(t[2]):
            out = ("mul", out, rewrite(t[1], rng))
        return out
    a, b = rewrite(t[1], rng), rewrite(t[2], rng)
    if k in ("add", "mul") and rng.random() < 0.6:
        return (k, b, a)
    if k == "sub":
        return ("add", a, ("neg", b))
    if k == "mul" and b[0] == "add":
        return ("add", ("mul", a, b[1]), ("mul", a, b[2]))
    return (k, a, b)


def mutate(t, rng):
    """A tree that usually has a different value."""
    k = t[0]
    if k == "n":
        return ("n", t[1] + rng.choice([1, -1, Fraction(1, 2)]))
    if k == "v":
        return ("add", t, ("n", Fraction(1)))
    if k in ("neg", "pow") or rng.random() < 0.5:
        return (k, mutate(t[1], rng), *t[2:])
    return (k, t[1], mutate(t[2], rng))


def oracle_equal(a, b, names, rng):
    """Compare two trees at random rational points. None if either is undefined."""
    agree = 0
    for _ in range(40):
        env = {v: Fraction(rng.randint(-50, 50), rng.randint(1, 9)) for v in names}
        try:
            if ev(a, env) != ev(b, env):
                return False
            agree += 1
        except ZeroDivisionError:
            continue
    return True if agree >= 5 else None


class TestAgainstIndependentOracle(unittest.TestCase):
    def fuzz(self, names, rounds, seed):
        rng, checked, rejected = random.Random(seed), 0, 0
        for _ in range(rounds):
            t = gen(rng, 4, names)
            other = rewrite(t, rng) if rng.random() < 0.5 else mutate(t, rng)
            want = oracle_equal(t, other, names, rng)
            if want is None:
                continue
            a, b = render(t, rng), render(other, rng)
            v = equivalent(a, b)
            self.assertEqual(v.correct, want, f"{a}\n   vs\n{b}\n-> {v.status}")
            if want:
                self.assertEqual(v.status, "equivalent")      # exact path, never sampled
            checked += 1
            rejected += not want
        return checked, rejected

    def test_constant_expressions(self):
        checked, rejected = self.fuzz([], 1500, 11)
        self.assertGreater(checked, 1000)
        self.assertGreater(rejected, 300)

    def test_polynomials_and_rational_functions(self):
        checked, rejected = self.fuzz(["x", "y"], 1500, 12)
        self.assertGreater(checked, 1000)
        self.assertGreater(rejected, 300)

    def test_constant_values_match_fraction_arithmetic(self):
        rng = random.Random(13)
        for _ in range(800):
            t = gen(rng, 4, [])
            try:
                want = ev(t, {})
            except ZeroDivisionError:
                self.assertFalse(equivalent(render(t, rng), "1").correct)
                continue
            self.assertEqual(exact(parse(render(t, rng))).rational(), want)


class TestSurds(unittest.TestCase):
    def test_square_roots_square_back(self):
        for n in range(0, 400):
            r = sqrt_const(Fraction(n))
            self.assertEqual((r * r).rational(), n)
            self.assertEqual(r.rational() is not None, int(n ** 0.5) ** 2 == n)

    def test_roots_of_fractions(self):
        rng = random.Random(5)
        for _ in range(300):
            q = Fraction(rng.randint(0, 200), rng.randint(1, 60))
            self.assertEqual((sqrt_const(q) * sqrt_const(q)).rational(), q)

    def test_denesting_identities(self):
        rng = random.Random(6)
        for _ in range(200):
            a, b, c = rng.randint(1, 9), rng.randint(1, 9), rng.choice([2, 3, 5, 6, 7])
            lhs = f"({a}+{b}\\sqrt{{{c}}})({a}-{b}\\sqrt{{{c}}})"
            self.assertTrue(equivalent(lhs, str(a * a - b * b * c)).correct)
            self.assertTrue(equivalent(f"\\frac{{1}}{{{a}+{b}\\sqrt{{{c}}}}}",
                                       f"\\frac{{{a}-{b}\\sqrt{{{c}}}}}{{{a * a - b * b * c}}}").correct)

    def test_ratio_refuses_to_be_hashed(self):
        with self.assertRaises(TypeError):
            hash(Ratio.const(1))


class TestRobustness(unittest.TestCase):
    def test_hostile_inputs_return_quickly_and_score_zero(self):
        hostile = ["(" * 5000 + "1" + ")" * 5000, "1+" * 900 + "1", "x^" * 300 + "2", "9^9^9^9^9",
                   "(a+b+c+d+e+f)^64", "\\frac" * 400, "{" * 900, "1/" * 800 + "1",
                   "\\sqrt{" * 300 + "2" + "}" * 300, "-" * 1500 + "1", "0^-1", "\x00\x01\x02",
                   "9" * 1900, "1/(x-x)", "((1,2),(3,", "= = =", ",,,,", "%%%", "|||"]
        for text in hostile:
            t0 = time.perf_counter()
            for v in (equivalent(text, "7"), verify(f"\\boxed{{{text}}}", "7")):
                self.assertEqual(v.reward, 0.0, text[:30])
            self.assertLess(time.perf_counter() - t0, 2.0, text[:30])

    def test_random_bytes_never_raise(self):
        rng = random.Random(9)
        alphabet = "0123456789xy+-*/^(){}[],.=%|\\ frac sqrt boxed text U inf or pi"
        for _ in range(3000):
            s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
            self.assertIn(equivalent(s, "x+1").reward, (0.0, 1.0))
            self.assertIn(verify(s, "x+1").reward, (0.0, 1.0))
            equivalent("x+1", s)

    def test_reward_is_deterministic(self):
        for cand, ref in [("sin(x)^2+cos(x)^2", "1"), ("2^x", "2^{x}"), ("\\ln(xy)", "\\ln x+\\ln y")]:
            self.assertEqual(len({equivalent(cand, ref) for _ in range(5)}), 1)


class TestExtract(unittest.TestCase):
    def test_boxed_with_nested_braces(self):
        self.assertEqual(extract("so \\boxed{\\frac{1}{\\sqrt{2}}} done"), ["\\frac{1}{\\sqrt{2}}"])

    def test_boxed_beats_answer_line(self):
        self.assertEqual(extract("Answer: 7\n\\boxed{8}"), ["8"])

    def test_last_answer_policy(self):
        text = "\\boxed{3} then \\boxed{4}"
        self.assertEqual(verify(text, "4").status, "ambiguous")
        self.assertTrue(verify(text, "4", Policy(multiple_answers="last")).correct)

    def test_long_unmarked_text_has_no_answer(self):
        self.assertEqual(extract("The value is somewhere around forty two.\nI am fairly sure."), [])


if __name__ == "__main__":
    unittest.main()
