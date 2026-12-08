# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Deterministic synthetic inputs for the server tests (frames, requests, calibration clips). Test-only helper.

The regression goldens in ``testdata/goldens.json`` were computed from these inputs, so the generators must stay
byte-for-byte unchanged.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

CAMERAS = ("over_shoulder_left_camera", "over_shoulder_right_camera", "wrist_cam")


def frames(T: int, H: int, W: int, seed: int = 0) -> np.ndarray:
    """(T, H, W, 3) uint8 pattern from integer arithmetic only."""
    t = np.arange(T, dtype=np.int64)[:, None, None, None]
    y = np.arange(H, dtype=np.int64)[None, :, None, None]
    x = np.arange(W, dtype=np.int64)[None, None, :, None]
    c = np.arange(3, dtype=np.int64)[None, None, None, :]
    v = (t * 31 + y * 7 + x * 13 + c * 101 + seed * 17) ^ ((y * x + 5 * t + seed) >> 3)
    return (v % 256).astype(np.uint8)


def _rot(axis: int, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m = np.eye(3)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


REST = _rot(1, np.pi / 2)  # gripper x axis pointing down


def pose(position, rotation) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = position
    return m


def request_arrays(L: int, n: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Poses / targets / gripper labels of a window of L frames and a plan of n steps (no frames)."""
    k = np.arange(L + n, dtype=np.float64)
    phase = 0.37 * seed
    pos = np.stack([0.4 + 0.01 * np.sin(0.2 * k + phase), 0.05 * np.cos(0.1 * k + phase), 0.3 + 0.002 * k], axis=1)
    rot = [_rot(2, 0.02 * np.sin(0.15 * kk + phase)) @ _rot(0, 0.01 * kk) @ REST for kk in k]
    measured = np.stack([pose(p, r) for p, r in zip(pos, rot)])
    lead = np.stack([pose(p + np.array([0.004, -0.003, 0.002 * (1 + seed % 3)]), _rot(1, 0.03) @ r)
                     for p, r in zip(pos, rot)])
    if n > 2:
        lead[L + n // 2, :3, 3] += np.array([0.09, 0.0, -0.06])  # a target far enough to clip
    gopen = np.where((k.astype(int) + seed) % 23 < 15, 1.0, 0.05).astype(np.float32)
    return {"poses": measured[:L], "commanded_poses": lead[:L], "gripper_open": gopen[:L],
            "plan_poses": measured[L:], "plan_targets": lead[L:], "plan_gripper_open": gopen[L:]}


STROKE_ORDER = ((2, 1), (2, -1), (1, -1), (1, 1), (0, -1), (0, 1), (4, -1), (4, 1), (5, -1), (5, 1), (3, 1), (3, -1))


def calibration_schedule(steps_per_stroke: int = 4, pause: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """(measured, commanded) (Tc, 4, 4) of a 12-stroke calibration sweep (out and back per axis), commanded moving
    2.7 mm or 0.031 rad per step along one base axis, measured lagging one step behind."""
    position, rotation = np.array([0.45, 0.0, 0.25]), REST.copy()
    commanded = [pose(position, rotation)]
    for dim, sign in STROKE_ORDER:
        for _ in range(steps_per_stroke):
            if dim < 3:
                position = position.copy()
                position[dim] += sign * 0.0027
            else:
                rotation = _rot(dim - 3, sign * 0.031) @ rotation
            commanded.append(pose(position, rotation))
        commanded.extend([pose(position, rotation)] * pause)
    commanded = np.stack(commanded)
    measured = np.concatenate([commanded[:1], commanded[:-1]])
    return measured, commanded


def write_calibration_clip(directory: Path, *, with_commanded: bool = True, cameras=CAMERAS) -> int:
    """A harness-layout clip (placeholder ``<camera>/video.mp4`` files, ``pose.pkl``, ``commanded_matrix.npy``);
    returns its frame count. Tests serve the videos with ``clip_frames``."""
    directory = Path(directory)
    measured, commanded = calibration_schedule()
    for camera in cameras:
        (directory / camera).mkdir(parents=True, exist_ok=True)
        (directory / camera / "video.mp4").write_bytes(b"")
    with open(directory / "pose.pkl", "wb") as handle:
        pickle.dump({"gripper_matrix": measured, "gripper_open": np.ones(len(measured), np.float32)}, handle)
    if with_commanded:
        np.save(directory / "commanded_matrix.npy", commanded.astype(np.float32))
    return len(measured)


def clip_frames(path, T: int, H: int = 72, W: int = 128) -> np.ndarray:
    """The frames a test serves for ``<clip>/<camera>/video.mp4`` (a per-camera pattern)."""
    seed = sum(Path(path).parent.name.encode()) % 97
    return frames(T, H, W, seed=seed)
