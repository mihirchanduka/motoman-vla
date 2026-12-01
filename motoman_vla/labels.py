from __future__ import annotations

import re

import numpy as np

INSTR = re.compile(r"stack the (\w+) cube on the (\w+) cube(?:, then the (\w+) cube on the \w+ cube)?")
MIN_HOLD = 15


def colors_of(instr: str) -> list[str]:
    m = INSTR.fullmatch(instr.strip())
    if not m:
        raise ValueError(instr)
    c1, c0, c2 = m.groups()
    return [c0, c1] + ([c2] if c2 else [])


def plan_text(c: list[str]) -> str:
    return " ".join(f"{i + 1}. {c[i + 1]} onto {c[i]}." for i in range(len(c) - 1))


def think_labels(grip_cmd: np.ndarray, c: list[str], stage0: int, holding_wrong: str | None = None) -> list[str]:
    closed = grip_cmd > 0.5
    n_f = len(closed)
    span_len = np.zeros(n_f, int)
    span_released = np.zeros(n_f, bool)
    i = 0
    while i < n_f:
        if closed[i]:
            j = i
            while j < n_f and closed[j]:
                j += 1
            span_len[i:j], span_released[i:j] = j - i, j < n_f
            i = j
        else:
            i += 1
    n, s, closed_for, out = len(c), stage0, 0, []
    wrong = holding_wrong if holding_wrong and closed[0] else None
    for f, g in enumerate(closed):
        if g:
            closed_for += 1
        elif closed_for:
            if closed_for >= MIN_HOLD and not wrong:
                s = min(s + 1, n - 1)
            closed_for, wrong = 0, None
        if wrong:
            out.append(f"put down the {wrong} cube")
        elif s >= n - 1:
            out.append("done")
        elif g and span_len[f] < MIN_HOLD and span_released[f]:
            out.append(f"missed the {c[s + 1]} cube, reopen")
        elif g:
            out.append(f"carry the {c[s + 1]} cube onto the {c[s]} cube")
        else:
            out.append(f"reach the {c[s + 1]} cube")
    return out
