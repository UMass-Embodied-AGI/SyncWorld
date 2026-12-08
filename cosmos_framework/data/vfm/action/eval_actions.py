# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The command actions of an evaluation episode: ``actions.npz`` next to its camera videos.

Every evaluation leaf -- an episode, or the calibration clip next to it -- holds ``<camera>/video.mp4`` and
``actions.npz`` with:

* ``action``: float64 ``(T, 7)``, one row per video frame. Row ``f`` is the command that moved the end effector
  from frame ``f - 1`` to frame ``f``: ``[dx, dy, dz cm, roll, pitch, yaw deg, gripper_open]`` in the robot base
  frame, the rotation as extrinsic-xyz euler angles (``command_actions``); ``gripper_open`` is 1 open / 0 closed
  after the command. Row 0 has no motion and carries frame 0's gripper state.
* ``source``: ``"command"`` (the controller's commands) or ``"pseudo_command"`` (derived from the recorded
  end-effector poses: ``command_actions.pose_fallback_steps``).
* calibration clips only, ``calib_frames``: int64 ``(K, L)``, the frames of the K calibration slots, each L
  frames long, in the order x+, x-, y+, y-, z+, z-, yaw+, yaw-, pitch+, pitch-, roll+, roll- (K = 12) or one
  direction per DoF (K = 6).

An item showing frames ``[f_0, ..., f_{L-1}]`` gets ``L - 1`` action rows, each aggregating the commands between
two shown frames (``command_actions.action7_for_frames``). ``examples/prepare_eval_actions.py`` writes the files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.spatial.transform import Rotation

from cosmos_framework.data.vfm.action import command_actions

FILE_NAME = "actions.npz"
SOURCE_COMMAND = "command"
SOURCE_PSEUDO = "pseudo_command"
SOURCES = (SOURCE_COMMAND, SOURCE_PSEUDO)
# Row f is the command INTO frame f, i.e. each frame is recorded after its command: an action rollout's alignment.
_ROW_KIND = "counterfactual"


@dataclass(frozen=True)
class EvalActions:
    """One leaf's ``actions.npz``."""

    action: np.ndarray  # (T, 7) float64
    source: str
    calib_frames: np.ndarray | None = None  # (K, L) int64, calibration clips only

    def __len__(self) -> int:
        return len(self.action)

    @cached_property
    def steps(self) -> command_actions.CommandSteps:
        euler = np.ascontiguousarray(self.action[:, 3:6], dtype=np.float64)
        return command_actions.CommandSteps(
            translation_cm=np.ascontiguousarray(self.action[:, :3], dtype=np.float64),
            rotvec_rad=Rotation.from_euler("xyz", euler, degrees=True).as_rotvec() if len(euler) else euler.copy(),
            euler_xyz_deg=euler,
            gripper_open=self.action[:, 6].astype(np.float32),
        )

    def item(self, frames) -> np.ndarray:
        """``(L - 1, 7)`` float32 action block of an item showing the L non-decreasing frame indices ``frames``."""
        return command_actions.action7_for_frames(self.steps, [int(f) for f in frames], _ROW_KIND)


def rows_from_steps(steps: command_actions.CommandSteps, kind: str, initial_open: float, num_frames: int) -> np.ndarray:
    """``(num_frames, 7)`` float64 per-frame rows of a rollout's command steps aligned by ``kind`` (``expert``: frame
    ``t`` recorded before command ``t``; ``counterfactual`` / ``calibration``: after it). ``initial_open`` is the
    expert's frame-0 gripper state."""
    n = int(num_frames)
    off = command_actions.action_offset(kind)
    if n < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")
    if n - 1 + off > len(steps):
        raise ValueError(f"{n} frames ({kind}) need {n - 1 + off} commands, the rollout has {len(steps)}")
    rows = np.zeros((n, 7), dtype=np.float64)
    rows[0, 6] = float(initial_open) if off == 0 else float(steps.gripper_open[0])
    g = np.arange(1, n) - 1 + off
    rows[1:, :3] = steps.translation_cm[g]
    rows[1:, 3:6] = steps.euler_xyz_deg[g]
    rows[1:, 6] = steps.gripper_open[g]
    return rows


def write(directory: str, action: np.ndarray, source: str, calib_frames=None) -> str:
    """Write ``<directory>/actions.npz``; returns its path."""
    a = np.asarray(action, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 7 or len(a) < 1 or not np.isfinite(a).all():
        raise ValueError(f"action must be a finite (T >= 1, 7) array, got shape {a.shape}")
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    members = {"action": a, "source": np.array(source)}
    if calib_frames is not None:
        c = np.asarray(calib_frames, dtype=np.int64)
        if c.ndim != 2 or c.size == 0 or c.min() < 0 or c.max() >= len(a) or np.any(np.diff(c, axis=1) < 0):
            raise ValueError(f"calib_frames must be (K, L) non-decreasing frame indices below {len(a)}")
        members["calib_frames"] = c
    path = os.path.join(directory, FILE_NAME)
    np.savez(path, **members)
    return path


def read(directory: str) -> EvalActions:
    """``<directory>/actions.npz``; FileNotFoundError when absent, ValueError when malformed."""
    path = os.path.join(directory, FILE_NAME)
    with np.load(path, allow_pickle=False) as z:
        if "action" not in z.files or "source" not in z.files:
            raise ValueError(f"{path}: needs 'action' and 'source'")
        action = np.asarray(z["action"], dtype=np.float64)
        source = str(z["source"])
        calib_frames = np.asarray(z["calib_frames"], dtype=np.int64) if "calib_frames" in z.files else None
    if action.ndim != 2 or action.shape[1] != 7 or len(action) < 1:
        raise ValueError(f"{path}: action of shape {action.shape}, expected (T, 7)")
    if source not in SOURCES:
        raise ValueError(f"{path}: source {source!r} is not one of {SOURCES}")
    if calib_frames is not None and (
        calib_frames.ndim != 2 or calib_frames.min() < 0 or calib_frames.max() >= len(action)
    ):
        raise ValueError(f"{path}: calib_frames of shape {calib_frames.shape} do not index its {len(action)} frames")
    return EvalActions(action, source, calib_frames)
