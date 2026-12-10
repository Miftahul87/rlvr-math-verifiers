# rlvr-math-verifiers

[![ci](https://github.com/Miftahul87/rlvr-math-verifiers/actions/workflows/ci.yml/badge.svg)](https://github.com/Miftahul87/rlvr-math-verifiers/actions/workflows/ci.yml)

[![ci](https://github.com/Miftahul87/rlvr-math-verifiers/actions/workflows/ci.yml/badge.svg)](https://github.com/Miftahul87/rlvr-math-verifiers/actions/workflows/ci.yml)

Deterministic **0 / 1 rewards for maths answers**, for reinforcement learning
with verifiable rewards (RLVR) and for grading benchmarks.

Given a model response and a reference answer it extracts the final answer and
decides whether the two are mathematically equal. `\frac{1}{\sqrt{2}}` equals
`\frac{\sqrt{2}}{2}`, `(x+1)^2` equals `x^2+2x+1`, `{2, 1}` equals `x = 1 or x = 2`,
and `0.33` does not equal `1/3`.

The core is an **exact** engine: rational arithmetic on polynomial fractions
with square roots. Where it applies there is no floating point and no random
sampling, so the reward cannot flip between runs and cannot be fooled by an
answer that is merely close. No dependencies (no SymPy).

```python
from mathverify import verify, equivalent, Policy

verify(r"So the area is \boxed{\frac{\pi}{2}}.", "0.5\\pi")
# Verdict(reward=1.0, status='equivalent', detail='', extracted='\\frac{\\pi}{2}')

verify(r"It is \boxed{3} or maybe \boxed{4}.", "3").status       # 'ambiguous', reward 0
equivalent("0.333", "1/3").correct                               # False
equivalent("0.333", "1/3", Policy(min_sig_figs=3)).status        # 'equivalent_rounded'
```

## Install

```bash
pip install git+https://github.com/Miftahul87/rlvr-math-verifiers
mathverify --help
```

Python 3.11+. You can also run it from a checkout with `python -m`.

## What it handles

| | examples |
|---|---|
| number formats | `0.5`, `1/2`, `\dfrac{3}{6}`, `2\frac{1}{3}`, `1 1/2`, `1,234.5`, `3 \times 10^{4}`, `50%` |
| surds, exactly | `\sqrt{8} = 2\sqrt{2}`, `\frac{1}{1+\sqrt{2}} = \sqrt{2}-1`, `8^{3/2} = 16\sqrt{2}` |
| pi as a symbol | `\frac{\pi}{2} = 0.5\pi`, and `3.14` is not `\pi` |
| polynomials and rational functions | expansion, factoring, common denominators, cancellation |
| equations | `2x = 10` equals `x = 5`; `y = 2x+1` equals `2x - y + 1 = 0` |
| sets and lists (unordered) | `\{1,2,3\}`, `1, 2`, `x = 1 \text{ or } x = 2` |
| tuples and intervals (ordered, bracket-sensitive) | `(1, 2)`, `[1, 2)`, `(-\infty, 0) \cup (0, \infty)` |
| functions, by sampling | `sin`, `cos`, `tan`, `ln`, `log`, `exp`, variable exponents |

Answer extraction looks for `\boxed{...}`, then an `answer is ...` /
`Answer: ...` line, then a GSM8K-style `#### ...` line. A one-line response
with no marker is taken as the answer itself.

### Verdict statuses

| status | reward | meaning |
|---|---|---|
| `equivalent` | 1 | proven equal by exact arithmetic |
| `equivalent_string` | 1 | not parseable, but literally identical to the reference |
| `equivalent_rounded` | 1 | correctly rounded decimal, only if the policy allows rounding |
| `equivalent_numeric` | 1 | equal at 8 fixed sample points (functions the exact engine does not cover) |
| `not_equivalent` | 0 | proven different |
| `ambiguous` | 0 | several different final answers |
| `no_answer` | 0 | no final answer found |
| `unparseable`, `unverifiable`, `bad_reference` | 0 | could not be read or decided |

Keeping `equivalent_numeric` separate matters for training: you can log it, or
turn it off with `Policy(allow_numeric=False)` and accept only proofs.

### Policy

The defaults are the strict choices.

| option | default | effect |
|---|---|---|
| `min_sig_figs` | `None` | decimals must be exact. With `N`, a decimal with at least N significant figures is accepted if it is the reference correctly rounded |
| `multiple_answers` | `"reject"` | several different final answers score 0 (stops hedging). `"last"` uses the last one |
| `percent` | `"either"` | `50%` matches a reference of `50` or `0.5`. `"strict"` allows only `0.5` |
| `allow_numeric` | `True` | sampled comparison for functions |

## Evidence that it is correct

Everything here is checked by `python -m unittest discover -s unit_tests -t .`
(17 tests, about 4 s).

* **166 labelled answer pairs** in `cases/equivalence.txt` and **17 labelled
  responses** in `cases/responses.txt`, each with a note saying what it tests.
  All are judged as labelled. This is a regression suite written alongside the
  code, not an independent benchmark.
* **Differential fuzzing against an independent oracle.** Random expression
  trees are rendered in randomly chosen notations, paired with either an
  algebraic rewrite (equal) or a mutation (usually different), and the verdict
  is compared with exact `Fraction` evaluation at 40 random rational points.
  2,863 pairs are decided per run (1,417 constant expressions and 1,446
  polynomial and rational expressions in two variables; 1,279 of them
  unequal), with no disagreement, and every equal pair is proven on the exact
  path.
* **800 random constant expressions** evaluate to exactly the value Python's
  `Fraction` arithmetic gives.
* **Surds:** `sqrt(n)^2 = n` for n from 0 to 399 and for 300 random fractions;
  400 conjugate identities.
* **Hostile input:** 19 pathological strings (5,000 nested brackets, power
  towers, a 64th power of six variables, broken LaTeX) each return reward 0 in
  under 2 s, and 3,000 random token strings never raise.

The surd test found a real bug: `\sqrt{0}` evaluated to 1.

## Command line

```bash
python -m mathverify check 'so the answer is \boxed{2\sqrt2}' '\sqrt{8}'
python -m mathverify check --bare '0.333' '1/3' --min-sig-figs 3
python -m mathverify grade responses.jsonl      # lines with "response" and "reference"
python -m mathverify cases                       # run the labelled cases
```

`grade` prints one verdict per line and a summary (mean reward and status
counts) on stderr.

## How the exact engine works

A value is a ratio of two polynomials with `Fraction` coefficients. Each prime
under a square root is its own symbol, so `sqrt(12)` is stored as `2*r3`, and
`r3*r3` is reduced to `3` during multiplication. Products of distinct prime
roots are linearly independent over the rationals, so a polynomial in them is
zero only if all its coefficients are zero. Two values `a/b` and `c/d` are
therefore equal exactly when `a*d - b*c` has no terms left. Equality is never
decided by rounding or sampling on this path.

Expansion is capped (4,000 terms, exponent 64). Past the cap the comparison
falls back to sampling, and if that is impossible the verdict is `unverifiable`.

## Known limitations

These are equal answers that the verifier **rejects**. They are pinned in the
cases file under "known limitations" so the behaviour is visible:

* `\sin^2 x` notation is not parsed (write `sin(x)^2`)
* adjacent intervals are not merged: `(1,2) \cup [2,3)` is not recognised as `(1,3)`
* e-notation (`1.5e3`) is read as the variable `e`
* bare unit words (`5 cm`) are read as variables; `\text{...}` units are dropped
* inequalities are only matched literally
* an answer line must contain only the answer: `the answer is 42 because ...` is rejected

Other limits:

* `equivalent_numeric` is evidence, not proof. Two different functions that
  agree at all 8 sample points in [0.5, 2.5] would be accepted. Sampling uses
  positive values, so `\sqrt{x^2} = x` is accepted.
* No complex numbers, matrices, vectors, subscripts, or roots other than
  square roots on the exact path (cube roots are compared by sampling).
* `e` is Euler's number in sampled comparisons and an ordinary symbol in exact
  ones. Both sides are treated the same way, so this only matters if a problem
  uses `e` as a variable next to `exp`.
* It has not been run against the answer keys of public datasets (MATH, GSM8K).
  Agreement with those graders is unmeasured.

## Layout

```
mathverify/algebra.py   exact polynomial fractions with square roots
mathverify/parser.py    LaTeX and plain text to a syntax tree; exact and float evaluation
mathverify/extract.py   final-answer extraction
mathverify/verify.py    structure (sets, tuples, intervals, equations), policy, verdict
cases/                  labelled pairs and responses
unit_tests/             cases, differential fuzz, surds, robustness
```

Tested locally on Python 3.11 and 3.13 on Linux.

## License

MIT
