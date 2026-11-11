"""Find the final answer in a model response."""
from __future__ import annotations

import re

_LINE = re.compile(r"(?i)\b(?:final answer|answer)\s*(?:is|=|:)\s*(.+)")
_GSM = re.compile(r"####\s*(.+)")


def _boxed(text: str) -> list:
    out, i = [], 0
    while True:
        hits = [(h, m) for m in ("\\boxed", "\\fbox") if (h := text.find(m, i)) >= 0]
        if not hits:
            return out
        pos, macro = min(hits)
        i = pos + len(macro)
        while text[i:i + 1] == " ":
            i += 1
        if text[i:i + 1] != "{":
            continue
        depth, start = 0, i
        for j in range(i, len(text)):
            depth += (text[j] == "{") - (text[j] == "}")
            if depth == 0:
                out.append(text[start + 1:j])
                i = j + 1
                break
        else:
            return out                      # unbalanced braces: ignore the tail


def _clean(s: str) -> str:
    s = s.strip().strip("*`").strip()
    return s.rstrip(".!;").rstrip().strip("*`").strip()


def extract(response: str) -> list:
    """Candidate final answers, in order of appearance.

    The strongest marker present wins: \\boxed{...}, then an 'answer is' /
    'Answer:' line, then a GSM8K-style '#### x' line. A response that is one
    short line with no marker is taken as the answer itself. Returns [] when
    nothing qualifies; the caller decides what several candidates mean.
    """
    boxed = [b.strip() for b in _boxed(response) if b.strip()]
    if boxed:
        return boxed
    if "\\boxed" in response or "\\fbox" in response:
        return []                           # an empty or broken box is not an answer
    for pattern in (_LINE, _GSM):
        found = [_clean(m.group(1)) for m in pattern.finditer(response)]
        found = [f for f in found if f]
        if found:
            return found
    stripped = response.strip()
    if stripped and "\n" not in stripped and len(stripped) <= 60:
        return [_clean(stripped)]
    return []
