# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Statistics against the reference results' comparisons (rebuilt from per-task counts)."""

import math

import pytest

from robolab_eval import stats
from robolab_eval.config import CONFIG_DIR, load_reference

REF = load_reference(CONFIG_DIR / "reference_results.toml")
LARGER = REF["tasks"].index("LargerObjectRaisinBoxInBinTask")


def _tables(a, b):
    return [(x, 10, y, 10) for x, y in zip(a, b)]


def _per_task(arm_key):
    return REF["arm"][arm_key]["per_task_successes"]


def test_preview_vs_nopreview_gpt_low_and_opus_medium_with_holm():
    tabs = _tables(_per_task("preview-gpt-low"), _per_task("nopreview-gpt-low"))
    tabs[LARGER] = (7, 9, 5, 9)
    gpt_low = stats.compare(tabs)
    assert (gpt_low["a"], gpt_low["b"], gpt_low["n"]) == (77, 62, 149)
    assert round(100 * gpt_low["mh_rd"], 1) == 10.1
    assert (round(100 * gpt_low["ci_lo"], 1), round(100 * gpt_low["ci_hi"], 1)) == (0.6, 19.6)
    assert round(gpt_low["p_two_sided"], 4) == 0.0508
    opus_medium = stats.compare(_tables(_per_task("preview-opus-medium"), _per_task("nopreview-opus-medium")))
    assert round(100 * opus_medium["mh_rd"], 1) == 20.7
    assert (round(100 * opus_medium["ci_lo"], 1), round(100 * opus_medium["ci_hi"], 1)) == (11.9, 29.5)
    assert opus_medium["p_two_sided"] < 1e-4
    adjusted = stats.holm([gpt_low["p_two_sided"], opus_medium["p_two_sided"]])
    assert round(adjusted[0], 4) == 0.0508 and adjusted[1] < 1e-4


def test_preview_vs_nopreview_gpt_medium():
    res = stats.compare(_tables(_per_task("preview-gpt-medium"), _per_task("nopreview-gpt-medium")))
    assert round(100 * res["mh_rd"], 1) == -3.3
    assert round(res["p_two_sided"], 3) == 0.566


def test_wilson_and_holm_basics():
    lo, hi = stats.wilson(101, 150)
    assert 0.59 < lo < 0.60 and 0.74 < hi < 0.75
    assert all(math.isnan(x) for x in stats.wilson(0, 0))
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_paired_tables_pairwise_exclusion():
    a = {("T1", 1): True, ("T1", 2): False, ("T2", 1): True}
    b = {("T1", 1): False, ("T1", 2): False, ("T2", 2): True}
    assert stats.paired_tables(a, b) == [(1, 2, 0, 2)]
