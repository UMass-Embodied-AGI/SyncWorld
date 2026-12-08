# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Calibration clips for world-model previews: the robot sweeps each pose axis out and back in a task's scene.

The multi-view SyncWorld checkpoints condition on a calibration clip (12 segments of 5 frames at interval 3; the
RoboLab server cuts them from the clip's commanded targets, ``commanded_matrix.npy``) in 90% of their training samples,
and trained with pose-axis relabelling, so without a clip they cannot tell which way a commanded motion goes until the
episode's history shows a few seconds of motion. Every harness episode of a task starts from the same default scene, so
one clip per task, recorded before the episodes, serves all of them (``record_calibration.py``).

The sweep follows SyncWorld's ``docs/visual_calibration.md``: the gripper stays open; the three translations in a random
order, then pitch, yaw and roll about the world axes, each with a random sign and magnitude (3-5 cm; pitch 20-30, yaw
18-27, roll 12-16 degrees), move out at constant speed, pause, move back and pause (9 steps). Rotations turn about the
gripper base, as the harness's plans do. Frames are labelled with their measured poses, like every SyncWorld
``pose.pkl`` and the harness's episode frames (``world_model.py``), and ``move_range.pkl`` records the realised
directions.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from policy_harness.geometry import (
    matrix_to_quat_wxyz,
    quat_from_rotvec_wxyz,
    quat_mul_wxyz,
    rotvec_from_quat_wxyz,
)
from policy_harness.world_model import pose_matrix

TRANSLATION_CM = (3.0, 5.0)
ROTATION_DEG = {"pitch": (20.0, 30.0), "yaw": (18.0, 27.0), "roll": (12.0, 16.0)}
SPEED_CM_PER_STEP = 0.27  # 12-19 steps for a 3-5 cm stroke
SPEED_DEG_PER_STEP = 1.8  # 7-17 steps for a 12-30 degree stroke
PAUSE_STEPS = 9
WARMUP_STEPS = 10  # unrecorded: the arm settles at the reset pose
WORLD_AXIS = {"x": 0, "y": 1, "z": 2, "roll": 0, "pitch": 1, "yaw": 2}
ORDER_NAMES = {"x": "X", "y": "Y", "z": "Z", "roll": "Roll", "pitch": "Pitch", "yaw": "Yaw"}


@dataclass(frozen=True)
class Sweep:
    axis: str  # x, y, z (translation, metres) or roll, pitch, yaw (rotation about the world axis, degrees)
    amount: float  # signed

    @property
    def name(self) -> str:
        return ORDER_NAMES[self.axis] + ("+" if self.amount > 0 else "-")


def task_seed(task: str) -> int:
    return int(hashlib.sha256(task.encode()).hexdigest()[:8], 16)


def sweep_plan(rng: np.random.Generator) -> list[Sweep]:
    """Translations in a random order, then pitch, yaw, roll; random signs and magnitudes."""
    translations = [
        Sweep(axis, float(rng.choice([-1.0, 1.0]) * rng.uniform(*TRANSLATION_CM) / 100.0))
        for axis in rng.permutation(["x", "y", "z"])
    ]
    rotations = [Sweep(axis, float(rng.choice([-1.0, 1.0]) * rng.uniform(*ROTATION_DEG[axis])))
                 for axis in ("pitch", "yaw", "roll")]
    return translations + rotations


def sweep_targets(
    position_m: np.ndarray, quat_wxyz: np.ndarray, sweeps: list[Sweep], *, pause: int = PAUSE_STEPS
) -> np.ndarray:
    """Absolute-IK rows ``(x, y, z, qw, qx, qy, qz, gripper)``: each sweep moves out at constant speed, holds
    ``pause`` steps, moves back to the start pose and holds ``pause`` steps; gripper open (0) throughout."""
    position = np.asarray(position_m, dtype=np.float64)
    quat = np.asarray(quat_wxyz, dtype=np.float64)
    rows: list[np.ndarray] = []
    for sweep in sweeps:
        unit = np.eye(3)[WORLD_AXIS[sweep.axis]]
        translation = sweep.axis in ("x", "y", "z")
        speed = SPEED_CM_PER_STEP / 100.0 if translation else SPEED_DEG_PER_STEP
        steps = max(1, math.ceil(abs(sweep.amount) / speed - 1e-9))

        def target(fraction: float) -> np.ndarray:
            if translation:
                return np.concatenate([position + unit * sweep.amount * fraction, quat, [0.0]])
            rotvec = unit * np.radians(sweep.amount) * fraction  # about the world axis through the gripper base
            return np.concatenate([position, quat_mul_wxyz(quat_from_rotvec_wxyz(rotvec), quat), [0.0]])

        rows += [target(k / steps) for k in range(1, steps + 1)] + [target(1.0)] * pause
        rows += [target(k / steps) for k in range(steps - 1, -1, -1)] + [target(0.0)] * pause
    return np.stack(rows)


def write_clip(
    directory: Path,
    frames: dict[str, list[np.ndarray]],
    poses: np.ndarray,
    gripper_open: np.ndarray,
    sweeps: list[Sweep],
    *,
    fps: float,
    metadata: dict[str, Any],
) -> None:
    """The SyncWorld layout: ``<camera>/video.mp4`` per camera, ``pose.pkl`` and ``move_range.pkl``."""
    import imageio.v2 as imageio

    directory.mkdir(parents=True, exist_ok=True)
    for camera, images in frames.items():
        (directory / camera).mkdir(exist_ok=True)
        with imageio.get_writer(
            directory / camera / "video.mp4", fps=fps, codec="libx264", quality=10, macro_block_size=8
        ) as writer:
            for image in images:
                writer.append_data(np.ascontiguousarray(image[..., :3]))
    poses = np.asarray(poses, dtype=np.float64)
    quats_xyzw = np.stack([np.roll(matrix_to_quat_wxyz(p[:3, :3]), -1) for p in poses])
    with open(directory / "move_range.pkl", "wb") as handle:
        pickle.dump(
            {
                "movement_order": [sweep.name for sweep in sweeps],
                "position_movements": {s.axis: s.amount for s in sweeps if s.axis in ("x", "y", "z")},
                "orientation_movements": {s.axis: s.amount for s in sweeps if s.axis not in ("x", "y", "z")},
                "gripper_open_command": 0.0,
                "warmup_steps": WARMUP_STEPS,
                "magnitude_scale": 1.0,
            },
            handle,
        )
    with open(directory / "pose.pkl", "wb") as handle:
        pickle.dump(
            {
                "gripper_pose": np.concatenate([poses[:, :3, 3], quats_xyzw], axis=1),
                "gripper_matrix": poses.astype(np.float32),
                "gripper_open": np.asarray(gripper_open, np.float64),
                "save_stride": 1,
            },
            handle,
        )
    (directory / "calibration.json").write_text(json.dumps(metadata, indent=2) + "\n")


def record(env: Any, obs: dict[str, Any], cameras: list[str], directory: Path, *, seed: int) -> dict[str, Any]:
    """Sweep the robot in ``env`` from its current pose and write the clip; returns its metadata."""
    import torch

    def images(observation: dict[str, Any]) -> dict[str, np.ndarray]:
        return {
            camera: observation["image_obs"][camera][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
            for camera in cameras
        }

    def measured_pose(observation: dict[str, Any]) -> np.ndarray:
        proprio = observation["proprio_obs"]
        return pose_matrix(proprio["ee_pos"][0].detach().cpu().numpy(), proprio["ee_quat"][0].detach().cpu().numpy())

    def step(row: np.ndarray) -> dict[str, Any]:
        return env.step(torch.as_tensor(row, device=env.device, dtype=torch.float32)[None])[0]

    start = measured_pose(obs)
    position, quat = start[:3, 3], matrix_to_quat_wxyz(start[:3, :3])
    hold = np.concatenate([position, quat, [0.0]])
    for _ in range(WARMUP_STEPS):
        obs = step(hold)
    sweeps = sweep_plan(np.random.default_rng(seed))
    rows = sweep_targets(position, quat, sweeps)
    frames = {camera: [image] for camera, image in images(obs).items()}
    measured, commanded = [measured_pose(obs)], [pose_matrix(position, quat)]
    for row in rows:
        obs = step(row)
        for camera, image in images(obs).items():
            frames[camera].append(image)
        measured.append(measured_pose(obs))
        commanded.append(pose_matrix(row[:3], row[3:7]))
    measured, commanded = np.stack(measured), np.stack(commanded)
    lag_cm = np.linalg.norm(measured[:, :3, 3] - commanded[:, :3, 3], axis=1) * 100
    lag_deg = np.degrees([np.linalg.norm(rotvec_from_quat_wxyz(matrix_to_quat_wxyz(m[:3, :3].T @ c[:3, :3])))
                          for m, c in zip(measured, commanded)])
    image_hw = next(iter(frames.values()))[0].shape[:2]
    metadata = {
        "frames": len(measured),
        "fps": 1.0 / env.step_dt,
        "cameras": cameras,
        "image_hw": list(image_hw),
        "seed": seed,
        "movement_order": [sweep.name for sweep in sweeps],
        "sweeps": [[sweep.axis, sweep.amount] for sweep in sweeps],
        "speed": {"cm_per_step": SPEED_CM_PER_STEP, "deg_per_step": SPEED_DEG_PER_STEP},
        "pause_steps": PAUSE_STEPS,
        "warmup_steps": WARMUP_STEPS,
        "labels": "measured end-effector pose of each frame; gripper open (1) throughout",
        "tracking_lag": {"cm_mean": float(lag_cm.mean()), "cm_max": float(lag_cm.max()),
                         "deg_mean": float(lag_deg.mean()), "deg_max": float(lag_deg.max())},
    }
    write_clip(directory, frames, measured, np.ones(len(measured)), sweeps, fps=metadata["fps"], metadata=metadata)
    np.save(directory / "commanded_matrix.npy", commanded.astype(np.float32))
    return metadata
