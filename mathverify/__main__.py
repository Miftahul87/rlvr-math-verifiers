"""Command line: compare two answers, grade a JSONL file, or run the labelled cases."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .verify import Policy, equivalent, verify


def load_cases(path: Path):
    """Yield (expect, candidate, reference, note, policy) from a cases file."""
    policy = Policy()
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.startswith("#"):
            continue
        if raw.startswith("@policy"):
            kv = dict(item.split("=") for item in raw.split()[1:])
            if "min_sig_figs" in kv:
                kv["min_sig_figs"] = int(kv["min_sig_figs"])
            policy = Policy(**kv)
            continue
        fields = [f.strip() for f in raw.split("||")]
        yield (*fields, policy) if len(fields) == 4 else (*fields, "", policy)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mathverify")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="compare a response with a reference answer")
    c.add_argument("response")
    c.add_argument("reference")
    c.add_argument("--bare", action="store_true", help="the response is the answer itself")
    c.add_argument("--min-sig-figs", type=int)
    g = sub.add_parser("grade", help="grade JSONL lines with 'response' and 'reference'")
    g.add_argument("file", type=Path)
    g.add_argument("--min-sig-figs", type=int)
    k = sub.add_parser("cases", help="run a labelled cases file")
    k.add_argument("file", type=Path, nargs="?", default=Path("cases/equivalence.txt"))
    a = ap.parse_args(argv)

    if a.cmd == "check":
        policy = Policy(min_sig_figs=a.min_sig_figs)
        v = (equivalent if a.bare else verify)(a.response, a.reference, policy)
        print(json.dumps(v.__dict__))
        return 0 if v.correct else 1
    if a.cmd == "grade":
        policy, counts, total = Policy(min_sig_figs=a.min_sig_figs), Counter(), 0.0
        for line in a.file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                v = verify(row["response"], str(row["reference"]), policy)
                counts[v.status] += 1
                total += v.reward
                print(json.dumps({"id": row.get("id"), **v.__dict__}))
        n = sum(counts.values())
        print(json.dumps({"n": n, "mean_reward": round(total / n, 4) if n else 0.0,
                          "statuses": dict(counts)}), file=sys.stderr)
        return 0
    wrong, n, statuses = 0, 0, Counter()
    for expect, cand, ref, note, policy in load_cases(a.file):
        v = equivalent(cand, ref, policy)
        n += 1
        statuses[v.status] += 1
        if v.correct != (expect == "Y"):
            wrong += 1
            print(f"WRONG  expected {expect}: {cand!r} vs {ref!r} ({note}) -> {v.status}")
    print(f"{n - wrong}/{n} cases as labelled  {dict(statuses)}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
