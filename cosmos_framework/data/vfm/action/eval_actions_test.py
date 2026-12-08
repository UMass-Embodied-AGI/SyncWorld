# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""eval_actions: per-frame rows give the action blocks the step-aligned commands give; the file round-trips."""

from __future__ import annotations

import numpy as np
import pytest

from cosmos_framework.data.vfm.action import command_actions, eval_actions

T = 40
FRAMES = (
    [0, 1, 2, 3],
    [0, 0, 0, 3, 6, 9],  # padded history at the episode start
    [5, 6, 7, 8, 9, 10, 11],
    [12, 15, 18, 21],  # a strided history
    [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 39],  # the last frame repeated
    [7, 7],
)


def random_steps(n: int, seed: int = 0) -> command_actions.CommandSteps:
    rng = np.random.default_rng(seed)
    arm = np.clip(rng.normal(0.0, 0.5, (n, 6)), -1.2, 1.2)
    grip = np.where((np.arange(n) // 7) % 2 == 0, -1.0, 1.0)
    grip[::5] = 0.0  # holds
    return command_actions.arm_gripper_to_steps(arm, grip, initial_open=1.0)


def pose_steps(n: int, seed: int = 1) -> tuple[command_actions.CommandSteps, np.ndarray]:
    rng = np.random.default_rng(seed)
    mats = np.tile(np.eye(4), (n, 1, 1))
    mats[:, :3, 3] = np.cumsum(rng.normal(0.0, 0.004, (n, 3)), axis=0)
    from scipy.spatial.transform import Rotation

    mats[:, :3, :3] = Rotation.from_rotvec(np.cumsum(rng.normal(0.0, 0.03, (n, 3)), axis=0)).as_matrix()
    gopen = (np.arange(n) % 17 < 9).astype(np.float64)
    return command_actions.pose_fallback_steps(mats, gopen), gopen


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["expert", "counterfactual", "calibration"])
def test_rows_give_the_action_blocks_of_the_aligned_steps(kind) -> None:
    steps = random_steps(T)
    initial_open = 0.0
    acts = eval_actions.EvalActions(eval_actions.rows_from_steps(steps, kind, initial_open, T), "command")
    for frames in FRAMES:
        want = command_actions.action7_for_frames(steps, frames, kind, initial_open=initial_open)
        np.testing.assert_allclose(acts.item(frames), want, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(acts.item(frames)[:, 6], want[:, 6])


@pytest.mark.L0
def test_pose_pseudo_command_rows_reproduce_the_pose_fallback_blocks() -> None:
    steps, gopen = pose_steps(T)
    rows = eval_actions.rows_from_steps(steps, "expert", float(gopen[0]), T)
    acts = eval_actions.EvalActions(rows, "pseudo_command")
    assert rows[0, :6].tolist() == [0.0] * 6 and rows[0, 6] == gopen[0]
    for frames in FRAMES:
        want = command_actions.action7_for_frames(steps, frames, "expert", initial_open=float(gopen[0]))
        got = acts.item(frames)
        assert got.dtype == np.float32 and got.shape == (len(frames) - 1, 7)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)
    assert float(np.abs(acts.item([4, 4])[0, :6]).sum()) == 0  # a repeated frame is zero motion


@pytest.mark.L0
def test_rows_need_the_commands_of_every_frame() -> None:
    with pytest.raises(ValueError, match="need"):
        eval_actions.rows_from_steps(random_steps(T - 1), "counterfactual", 1.0, T)
    assert eval_actions.rows_from_steps(random_steps(T - 1), "expert", 1.0, T).shape == (T, 7)


@pytest.mark.L0
def test_file_round_trip_and_validation(tmp_path) -> None:
    rows = eval_actions.rows_from_steps(random_steps(T), "expert", 1.0, T)
    slots = np.arange(60).reshape(12, 5) % T
    slots.sort(axis=1)
    eval_actions.write(str(tmp_path), rows, "command", calib_frames=slots)
    got = eval_actions.read(str(tmp_path))
    assert got.source == "command" and np.array_equal(got.action, rows) and np.array_equal(got.calib_frames, slots)
    assert eval_actions.read(str(tmp_path)).calib_frames.dtype == np.int64
    eval_actions.write(str(tmp_path), rows, "pseudo_command")
    assert eval_actions.read(str(tmp_path)).calib_frames is None
    with pytest.raises(ValueError, match="source"):
        eval_actions.write(str(tmp_path), rows, "pose")
    with pytest.raises(ValueError, match="calib_frames"):
        eval_actions.write(str(tmp_path), rows, "command", calib_frames=[[0, 1, T]])
    with pytest.raises(ValueError, match="action"):
        eval_actions.write(str(tmp_path), rows[:, :6], "command")
    np.savez(tmp_path / eval_actions.FILE_NAME, action=rows)
    with pytest.raises(ValueError, match="source"):
        eval_actions.read(str(tmp_path))
    with pytest.raises(FileNotFoundError):
        eval_actions.read(str(tmp_path / "missing"))
