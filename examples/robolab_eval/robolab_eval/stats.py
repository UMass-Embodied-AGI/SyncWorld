# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Statistics of the reference evaluation (standard library only).

- Wilson score interval for a success rate.
- Mantel-Haenszel risk difference across task strata with Sato's (1989) variance and its 95 % interval.
- Exact test stratified by task: the distribution of arm A's total successes given each task's total successes
  (hypergeometric per task, convolved); two-sided p = min(1, 2 * min(P(>= obs), P(<= obs))).
- Holm step-down adjustment.

A stratum (table) is ``(successes_a, n_a, successes_b, n_b)``; for paired keys n_a == n_b.
"""

from __future__ import annotations

import math
from collections import defaultdict

Table = tuple[int, int, int, int]


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def exact_stratified(tables: list[Table]) -> tuple[float, float]:
    """(P(sum of A's successes >= observed), P(<= observed)) given each stratum's total successes."""
    dist: dict[int, float] = {0: 1.0}
    for a, n1, c, n2 in tables:
        m, n = a + c, n1 + n2
        h = {x: math.comb(n1, x) * math.comb(n2, m - x) / math.comb(n, m) for x in range(max(0, m - n2), min(n1, m) + 1)}
        nd: dict[int, float] = defaultdict(float)
        for s, p in dist.items():
            for x, q in h.items():
                nd[s + x] += p * q
        dist = nd
    obs = sum(t[0] for t in tables)
    return sum(p for s, p in dist.items() if s >= obs), sum(p for s, p in dist.items() if s <= obs)


def mh_rd_sato(tables: list[Table]) -> tuple[float, float, float]:
    """MH risk difference (A - B) and Sato's 95 % interval."""
    w = p_sum = q_sum = num = 0.0
    for a, n1, c, n0 in tables:
        total = n1 + n0
        num += (a * n0 - c * n1) / total
        w += n1 * n0 / total
        p_sum += (n1 * n1 * c - n0 * n0 * a + n1 * n0 * (n0 - n1) / 2) / total**2
        q_sum += (a * (n0 - c) + c * (n1 - a)) / (2 * total)
    if w == 0:
        return (math.nan, math.nan, math.nan)
    rd = num / w
    se = math.sqrt(max((rd * p_sum + q_sum) / w**2, 0.0))
    return rd, rd - 1.96 * se, rd + 1.96 * se


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    out = [0.0] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        out[index] = running
    return out


def paired_tables(a: dict[tuple[str, int], bool], b: dict[tuple[str, int], bool]) -> list[Table]:
    """Per-task tables over the (task, episode) keys both arms have (pairwise exclusion)."""
    by_task: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for key in sorted(set(a) & set(b)):
        by_task[key[0]].append((a[key], b[key]))
    return [(sum(x for x, _ in pairs), len(pairs), sum(y for _, y in pairs), len(pairs))
            for _, pairs in sorted(by_task.items())]


def compare(tables: list[Table]) -> dict[str, float]:
    ge, le = exact_stratified(tables)
    rd, lo, hi = mh_rd_sato(tables)
    return {"a": sum(t[0] for t in tables), "b": sum(t[2] for t in tables), "n": sum(t[1] for t in tables),
            "strata": len(tables), "mh_rd": rd, "ci_lo": lo, "ci_hi": hi, "p_ge": ge, "p_le": le,
            "p_two_sided": min(1.0, 2 * min(ge, le))}
