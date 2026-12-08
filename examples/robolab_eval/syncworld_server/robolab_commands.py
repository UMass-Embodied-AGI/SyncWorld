# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""RoboLab absolute-IK targets -> the command rows a command-trained SyncWorld checkpoint conditions on.

A command-trained checkpoint conditions on robot COMMANDS, not on realized pose deltas: every action row is
``[dx, dy, dz cm, euler_xyz deg, gripper_open]`` of an OSC_POSE-style base-frame command, converted by a pure unit
change (``cosmos_framework.data.vfm.action.command_actions``, the training code's conversion). RoboLab has no such
commands: its policy sends absolute IK targets for the Robotiq base_link. This module turns them into the native OSC
delta commands that would give the controller the same goals (the ``osc_grip`` law, grip-site rows):

* point: the grip site S, the open pad midpoint, ``GRIP_SITE_M`` in the base_link frame (S = p + R s), base frame =
  world on RoboLab (robot root at the origin, identity rotation);
* executed step (target T moves frame k -> k + 1, starting from the measured pose M_k of frame k):
  ``v = [(T S - M_k S) / 0.05 m, rotvec(R_T R_Mk^T) / 0.5 rad]`` (base-axis rotation vector, left-multiplied),
  gripper ``+1`` close / ``-1`` open;
* planned step (plan target k): the same, but from the pose a first-order tracker at S predicts from the measured
  current pose: ``S^ += 0.262 (T_k S - S^)``, ``R^ = exp(0.274 rotvec(R_Tk R^^T)) R^`` (``TRACKER_GAINS``, a fit of
  the RoboLab controller's per-step response). No future measurement is used;
* units and items: ``command_actions.arm_gripper_to_steps`` (clip to +-1, cm = 5 v, euler_xyz of rotvec 0.5 v,
  gripper_open = 1 for open) and ``action7_for_frames`` (an item row over several steps sums the cm, composes the
  rotations later-on-the-left and takes the gripper after the last command; a repeated frame is zero motion);
* calibration (``calib_command_plan``): a harness calibration clip stores the measured pose (``pose.pkl``) and the
  commanded target (``commanded_matrix.npy``) of every frame, so its commands follow the same law. Its 12 strokes
  (6 axes x out and back) are cut from the target schedule, and each slot spans the stroke like training's
  calibration command segments.

Frame k of a harness window is the observation before control step k; ``commanded[k]`` is the target of the step that
produced it, so the command moving frame k -> k + 1 is ``(commanded[k + 1], measured[k])``. Needs only NumPy, SciPy
and ``command_actions`` (itself NumPy + SciPy), so the orchestrator's clip check imports it in the Isaac env too.
"""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from cosmos_framework.data.vfm.action import command_actions as ca

COMMAND_ACTIONS_FILE = Path(ca.__file__).resolve()
LAW = "osc_grip (grip_site rows)"

GRIP_SITE_M = np.array([0.1301, 0.0, 0.0])   # Robotiq open pad midpoint in the base_link frame
TRANSLATION_M_PER_UNIT = 0.05                 # one normalized command unit (OSC_POSE output_max)
ROTATION_RAD_PER_UNIT = 0.5
TRACKER_GAINS = (0.262, 0.274)                # position / rotation error closed per control step (tracker fit)
GRIPPER_OPEN_THRESHOLD = 0.6                  # training's gripper_open binarization
CALIB_MOVE_M = 1e-5                           # a calibration target moves when its position changes by more ...
CALIB_MOVE_RAD = 1e-4                         # ... or its orientation by more (one sweep step: 2.7 mm / 31 mrad)


def command_module_sha256() -> str:
    """sha256 of the imported ``command_actions.py`` (recorded in the conditioning)."""
    return hashlib.sha256(COMMAND_ACTIONS_FILE.read_bytes()).hexdigest()


def grip_site(poses: np.ndarray) -> np.ndarray:
    """``(..., 4, 4)`` base_link poses -> ``(..., 3)`` grip-site positions."""
    poses = np.asarray(poses, dtype=np.float64)
    return poses[..., :3, 3] + poses[..., :3, :3] @ GRIP_SITE_M


def _rotvec(rotation_to: np.ndarray, rotation_from: np.ndarray) -> np.ndarray:
    """Base-axis rotation vectors of ``R_to R_from^T`` (batched over leading dims)."""
    rel = np.asarray(rotation_to, dtype=np.float64) @ np.swapaxes(np.asarray(rotation_from, dtype=np.float64), -1, -2)
    return Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec().reshape(rel.shape[:-2] + (3,))


def executed_commands(targets: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """``(N, 6)`` normalized (unclipped) commands of executed steps: step i drives the measured pose ``starts[i]``
    towards the absolute target ``targets[i]`` (both ``(N, 4, 4)``, base_link)."""
    targets = np.asarray(targets, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.float64)
    if targets.shape != starts.shape or targets.shape[1:] != (4, 4):
        raise ValueError(f"targets {targets.shape} and starts {starts.shape} must both be (N, 4, 4)")
    if not len(targets):
        return np.zeros((0, 6))
    return np.concatenate([(grip_site(targets) - grip_site(starts)) / TRANSLATION_M_PER_UNIT,
                           _rotvec(targets[:, :3, :3], starts[:, :3, :3]) / ROTATION_RAD_PER_UNIT], axis=1)


def planned_commands(targets: np.ndarray, start: np.ndarray, gains: tuple[float, float] = TRACKER_GAINS) -> np.ndarray:
    """``(N, 6)`` normalized (unclipped) commands of planned steps from the measured current pose ``start``: each step
    starts where the tracker at the grip site has brought the previous one."""
    targets = np.asarray(targets, dtype=np.float64)
    start = np.asarray(start, dtype=np.float64)
    if targets.ndim != 3 or targets.shape[1:] != (4, 4) or start.shape != (4, 4):
        raise ValueError(f"targets must be (N, 4, 4) and start (4, 4), got {targets.shape} and {start.shape}")
    gain_p, gain_r = gains
    site, rotation = grip_site(start), start[:3, :3].copy()
    rows = np.zeros((len(targets), 6))
    for k, (goal_site, goal) in enumerate(zip(grip_site(targets), targets[:, :3, :3])):
        offset = goal_site - site
        turn = _rotvec(goal, rotation)
        rows[k] = np.r_[offset / TRANSLATION_M_PER_UNIT, turn / ROTATION_RAD_PER_UNIT]
        site = site + gain_p * offset
        rotation = Rotation.from_rotvec(gain_r * turn).as_matrix() @ rotation
    return rows


def gripper_commands(gripper_open: np.ndarray) -> np.ndarray:
    """Commanded gripper-open labels (1 = open) -> robosuite-sign commands (+1 close, -1 open)."""
    return np.where(np.asarray(gripper_open, dtype=np.float64).reshape(-1) > GRIPPER_OPEN_THRESHOLD, -1.0, 1.0)


@dataclass(frozen=True)
class Commands:
    """Per-step commands of one timeline (row f moves frame f -> f + 1, training's ``expert`` alignment) and the
    action block of any item over it."""

    steps: object            # command_actions.CommandSteps
    initial_open: float      # gripper state of frame 0 (a repeated frame 0 carries it)
    arm: np.ndarray          # (N, 6) normalized commands before the clip (diagnostics)

    def item(self, frames) -> np.ndarray:
        """``(len(frames) - 1, 7)`` float32 rows [cm, euler_xyz deg, gripper_open] (``action7_for_frames``)."""
        return ca.action7_for_frames(self.steps, [int(f) for f in frames], "expert", initial_open=self.initial_open)

    @property
    def clipped_share(self) -> float:
        """Share of arm entries the +-1 command range clips."""
        return float(np.mean(np.abs(self.arm) > 1.0)) if self.arm.size else 0.0


def commands(arm: np.ndarray, gripper: np.ndarray, initial_open: float) -> Commands:
    arm = np.asarray(arm, dtype=np.float64).reshape(-1, 6)
    steps = ca.arm_gripper_to_steps(arm, np.asarray(gripper, dtype=np.float64), hold="carry",
                                    initial_open=float(initial_open), clip=True)
    return Commands(steps, float(initial_open), arm)


def request_commands(poses: np.ndarray, commanded: np.ndarray, gripper_open: np.ndarray, plan_targets: np.ndarray,
                     plan_gripper_open: np.ndarray, total: int, gains: tuple[float, float] = TRACKER_GAINS) -> Commands:
    """The commands of a world-model request's whole timeline: the ``L`` real frames (``poses`` = measured,
    ``commanded`` = the target of the step that produced each frame, ``gripper_open`` = its commanded gripper), then
    the plan (absolute ``plan_targets`` from the last real frame on), then the last target held up to ``total``
    commands (the frames of a last round beyond the plan). Row f moves frame f -> f + 1."""
    poses = np.asarray(poses, dtype=np.float64)
    commanded = np.asarray(commanded, dtype=np.float64)
    gripper_open = np.asarray(gripper_open, dtype=np.float64).reshape(-1)
    plan_targets = np.asarray(plan_targets, dtype=np.float64)
    plan_gripper_open = np.asarray(plan_gripper_open, dtype=np.float64).reshape(-1)
    L, steps = len(poses), len(plan_targets)
    if (poses.shape[1:] != (4, 4) or commanded.shape != poses.shape or len(gripper_open) != L or L < 1
            or plan_targets.shape[1:] != (4, 4) or len(plan_gripper_open) != steps or steps < 1):
        raise ValueError(f"inconsistent command request: poses {poses.shape}, commanded {commanded.shape}, gripper "
                         f"{gripper_open.shape}, plan targets {plan_targets.shape}, plan gripper {plan_gripper_open.shape}")
    pad = int(total) - (L - 1) - steps
    if pad < 0:
        raise ValueError(f"{total} commands cannot hold {L - 1} executed and {steps} planned steps")
    targets = np.concatenate([plan_targets, np.repeat(plan_targets[-1:], pad, axis=0)])
    plan_open = np.concatenate([plan_gripper_open, np.repeat(plan_gripper_open[-1:], pad)])
    arm = np.concatenate([executed_commands(commanded[1:], poses[:-1]), planned_commands(targets, poses[-1], gains)])
    gripper = np.concatenate([gripper_commands(gripper_open[1:]), gripper_commands(plan_open)])
    return commands(arm, gripper, float(gripper_open[0] > GRIPPER_OPEN_THRESHOLD))


# ------------------------------------------------------------------------------------------------- calibration
@dataclass(frozen=True)
class Stroke:
    dim: int      # command dim 0..5 (dx dy dz drx dry drz, base axes)
    sign: int     # +1 / -1
    first: int    # first command (row) whose target moves
    last: int     # last such command (inclusive)


def calib_strokes(commanded: np.ndarray) -> list[Stroke]:
    """The clip's strokes: maximal runs of consecutive commands whose target moves along one base axis with one sign
    (command j's target is ``commanded[j + 1]``; a sweep step moves 2.7 mm or 1.8 deg about a world axis)."""
    commanded = np.asarray(commanded, dtype=np.float64)
    move = np.concatenate([commanded[1:, :3, 3] - commanded[:-1, :3, 3],
                           _rotvec(commanded[1:, :3, :3], commanded[:-1, :3, :3])], axis=1)
    scale = np.array([CALIB_MOVE_M] * 3 + [CALIB_MOVE_RAD] * 3)
    strokes: list[Stroke] = []
    for j, m in enumerate(move):
        dims = np.flatnonzero(np.abs(m) > scale)
        if len(dims) == 0:
            continue
        if len(dims) != 1:
            raise ValueError(f"calibration command {j} moves the target along {len(dims)} axes")
        dim, sign = int(dims[0]), int(np.sign(m[dims[0]]))
        if strokes and strokes[-1].last == j - 1 and (strokes[-1].dim, strokes[-1].sign) == (dim, sign):
            strokes[-1] = Stroke(dim, sign, strokes[-1].first, j)
        else:
            strokes.append(Stroke(dim, sign, j, j))
    return strokes


def calib_command_plan(clip: Path, seg_len: int = 5) -> tuple[list[list[int]], Commands]:
    """A harness calibration clip's 12 slots (frame lists of ``seg_len``, in training's order x+ x- y+ y- z+ z- yaw+
    yaw- pitch+ pitch- roll+ roll-) and its commands. A stroke over commands j0..j1 moves frames j0 .. j1 + 1; like
    training (a stroke's frames plus the ~2 frames the response takes to settle) the slot spans frames
    ``round(linspace(j0, min(Tc - 1, j1 + 3), seg_len))``; its rows sum / compose the commands in between."""
    clip = Path(clip)
    with open(clip / "pose.pkl", "rb") as handle:
        measured = np.asarray(pickle.load(handle)["gripper_matrix"], dtype=np.float64)
    commanded = np.asarray(np.load(clip / "commanded_matrix.npy"), dtype=np.float64)
    if measured.shape != commanded.shape or measured.shape[1:] != (4, 4) or len(measured) < 2:
        raise ValueError(f"{clip}: pose.pkl {measured.shape} and commanded_matrix.npy {commanded.shape} disagree")
    strokes = calib_strokes(commanded)
    by_key = {}
    for stroke in strokes:
        key = (stroke.dim, stroke.sign)
        if key in by_key:
            raise ValueError(f"{clip}: two strokes on dim {stroke.dim} sign {stroke.sign:+d}")
        by_key[key] = stroke
    if sorted(by_key) != sorted(ca.CALIB_STROKE_SLOTS):
        raise ValueError(f"{clip}: strokes {sorted(by_key)} do not cover every axis out and back")
    Tc = len(measured)
    slots = [np.round(np.linspace(by_key[key].first, min(Tc - 1, by_key[key].last + 3), seg_len)).astype(int).tolist()
             for key in ca.CALIB_STROKE_SLOTS]
    arm = executed_commands(commanded[1:], measured[:-1])
    return slots, commands(arm, -np.ones(len(arm)), 1.0)


def describe() -> dict:
    """The command conditioning in one JSON-able dict (the server's conditioning and registry entry)."""
    return {"law": LAW, "grip_site_m": GRIP_SITE_M.tolist(),
            "units": [TRANSLATION_M_PER_UNIT, ROTATION_RAD_PER_UNIT], "tracker_gains": list(TRACKER_GAINS),
            "command_module_sha256": command_module_sha256()}
