# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from syncworld_server import _synthetic, robolab_commands, server

GOLDENS = json.loads((Path(__file__).parent / "testdata" / "goldens.json").read_text())
COMMAND_ACTIONS = server.REPO_ROOT / "cosmos_framework" / "data" / "vfm" / "action" / "command_actions.py"
# sha256 of the training code's command conversion that the server imports: recorded in every conditioning record
# (and compared by the orchestrator), so change it only together with that file.
COMMAND_ACTIONS_SHA256 = "a12214369703dee698d1aa4976a1cf64f91d054be8f7e066537c825338cc6f17"


def test_command_actions_hash_pinned():
    assert robolab_commands.COMMAND_ACTIONS_FILE == COMMAND_ACTIONS.resolve()  # this repository's copy
    assert hashlib.sha256(COMMAND_ACTIONS.read_bytes()).hexdigest() == COMMAND_ACTIONS_SHA256
    assert robolab_commands.command_module_sha256() == COMMAND_ACTIONS_SHA256


def test_describe():
    assert robolab_commands.describe() == {
        "law": "osc_grip (grip_site rows)", "grip_site_m": [0.1301, 0.0, 0.0], "units": [0.05, 0.5],
        "tracker_gains": [0.262, 0.274], "command_module_sha256": COMMAND_ACTIONS_SHA256}


@pytest.mark.parametrize("case", GOLDENS["request_commands"], ids=lambda c: f"L{c['L']}_n{c['n']}_s{c['seed']}")
def test_request_commands_match_goldens(case):
    req = _synthetic.request_arrays(case["L"], case["n"], seed=case["seed"])
    cmds = robolab_commands.request_commands(req["poses"], req["commanded_poses"], req["gripper_open"],
                                             req["plan_targets"], req["plan_gripper_open"], total=case["total"])
    assert len(cmds.steps) == case["total"]
    assert cmds.initial_open == case["initial_open"]
    assert cmds.clipped_share == pytest.approx(case["clipped_share"], abs=1e-12)
    np.testing.assert_allclose(cmds.item(case["cf_frames"]), case["cf_rows"], rtol=0, atol=1e-4)
    np.testing.assert_allclose(cmds.item(case["history_frames"]), case["history_rows"], rtol=0, atol=1e-4)


def test_request_commands_validation():
    req = _synthetic.request_arrays(5, 3)
    args = (req["poses"], req["commanded_poses"], req["gripper_open"], req["plan_targets"], req["plan_gripper_open"])
    with pytest.raises(ValueError, match="cannot hold"):
        robolab_commands.request_commands(*args, total=5)
    with pytest.raises(ValueError, match="inconsistent command request"):
        robolab_commands.request_commands(req["poses"], req["commanded_poses"][:-1], *args[2:], total=20)


def test_calibration_plan_matches_goldens(tmp_path):
    golden = GOLDENS["calibration_plan"]
    assert _synthetic.write_calibration_clip(tmp_path) == golden["Tc"]
    slots, cmds = robolab_commands.calib_command_plan(tmp_path, seg_len=5)
    assert slots == golden["slots"] and len(slots) == 12
    for frames, rows in zip(slots, golden["rows"]):
        np.testing.assert_allclose(cmds.item(frames), rows, rtol=0, atol=1e-4)


def test_calibration_plan_errors(tmp_path):
    measured, commanded = _synthetic.calibration_schedule()
    _synthetic.write_calibration_clip(tmp_path)
    np.save(tmp_path / "commanded_matrix.npy", commanded[:-1].astype(np.float32))
    with pytest.raises(ValueError, match="disagree"):
        robolab_commands.calib_command_plan(tmp_path)
    truncated = np.concatenate([commanded[:30], commanded[30:31].repeat(len(commanded) - 30, 0)])  # strokes stop
    np.save(tmp_path / "commanded_matrix.npy", truncated)
    with pytest.raises(ValueError, match="do not cover every axis"):
        robolab_commands.calib_command_plan(tmp_path)
    diagonal = commanded.copy()
    diagonal[5:, :3, 3] += np.array([0.001, 0.001, 0.0])
    np.save(tmp_path / "commanded_matrix.npy", diagonal)
    with pytest.raises(ValueError, match="moves the target along 2 axes"):
        robolab_commands.calib_command_plan(tmp_path)
