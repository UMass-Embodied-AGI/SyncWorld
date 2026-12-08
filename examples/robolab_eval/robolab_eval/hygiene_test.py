# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Neutral run directories and labels."""

import pytest

from robolab_eval import hygiene


@pytest.mark.parametrize("path", [
    "/data/runs/round1", "/data/runs/arm_007", "/scratch/eval_2026_12/batch-a", "/home/u/references_old",
    "/data/swmstuff",
])
def test_neutral_paths(path):
    assert hygiene.problems(path) == []
    assert hygiene.check_run_dir(path) == []


@pytest.mark.parametrize("path", [
    "/data/runs/wm_low", "/data/WM-arm", "/data/none", "/data/baseline_1", "/data/oracle", "/data/ref",
    "/data/world_runs", "/data/SyncWorld/x", "/data/imagination", "/data/previews",
    "/data/cosmos", "/data/calib_runs", "/data/runs/arm1_wm2",
])
def test_non_neutral_paths(path):
    assert hygiene.problems(path)
    with pytest.raises(hygiene.NeutralityError):
        hygiene.check_run_dir(path)
    assert hygiene.check_run_dir(path, allow=True)


def test_labels():
    hygiene.check_label("arm_007")
    for bad in ("arm a", "wm_arm", "arm/1", "none", "x" * 3 + "$"):
        with pytest.raises(hygiene.NeutralityError):
            hygiene.check_label(bad)


def test_configured_labels_are_neutral():
    from robolab_eval.config import load_all

    for arm in load_all().arms.values():
        hygiene.check_label(arm.label)
