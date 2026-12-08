# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Imagination by a video world model served over HTTP (registry protocol ``syncworld_imagine_v2``).

The world model sees what a deployed model would see: the recent real frames of the cameras the server reads (its
registry entry lists them), then the plan. It predicts those cameras; the policy is shown the predictions of the
cameras it also observes. A server whose registry entry declares ``frame_stride`` (and ``pred_frames_per_round``)
receives only the frames its sparse history reads, with their indices in ``frame_indices`` (a third of the window for a
one-round plan at stride 3); the labels below cover every frame.

The servers condition on robot commands (registry ``"action_source": "command"``, ``serve_world_model.py``) and derive
the ``osc_grip`` command rows themselves from absolute IK targets. A request labels every frame of the window with its
measured end-effector pose (``poses``, ``(L, 4, 4)``), the target of the step that produced it (``commanded_poses``;
the episode's first frame: its measured pose) and that step's commanded gripper state (``gripper_open``, 1 for open).
The plan is given by its rows' absolute targets (``plan_poses`` and ``plan_targets``, both ``(n, 4, 4)``, the rows as
passed) and gripper states (``plan_gripper_open``). A registry entry with another ``action_source`` is refused.

Only the standard library and NumPy are imported, because the client runs in the Isaac env.
"""

from __future__ import annotations

import http.client
import io
import json
import random
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from policy_harness.geometry import quat_to_matrix_wxyz
from policy_harness.imagination import Imagination, ImaginationError

PROTOCOL = "syncworld_imagine_v2"
FRAMES_PREFIX = "frames__"
CALIBRATION_KEY = "calibration_dir"
# With a registry ``frame_stride``, ``frames__<camera>`` holds only these indices of the window (see sent_frames).
FRAME_INDICES_KEY = "frame_indices"
# The registry ``action_source`` every server must declare: its model conditions on commands (module docstring).
COMMAND = "command"
# The plan's absolute targets, float64 (n, 4, 4) (``action_poses`` of the rows as passed).
PLAN_TARGETS_KEY = "plan_targets"
# The target of the step that produced each frame of ``poses``, float64 (L, 4, 4).
COMMANDED_POSES_KEY = "commanded_poses"


def pose_matrix(position_m: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = quat_to_matrix_wxyz(np.asarray(quat_wxyz, dtype=np.float64))
    matrix[:3, 3] = np.asarray(position_m, dtype=np.float64)
    return matrix


def action_poses(actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Absolute-IK rows ``(x, y, z, qw, qx, qy, qz, gripper)`` -> ``(steps, 4, 4)`` targets and gripper-open labels."""
    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 8:
        raise ValueError(f"world-model imagination needs absolute-IK rows of 8 values, got {actions.shape}")
    poses = np.stack([pose_matrix(row[:3], row[3:7]) for row in actions])
    return poses, (actions[:, 7] < 0.5).astype(np.float32)


@dataclass
class _Frame:
    images: dict[str, np.ndarray]
    measured: np.ndarray
    commanded: np.ndarray  # the target of the step that produced the frame (the first frame: its measured pose)
    gripper_open: float


class EpisodeFrames:
    """The recent real frames of some cameras, each with its measured pose, the target of the step that produced it
    and that step's commanded gripper state (see the module docstring)."""

    def __init__(self, cameras: Sequence[str], max_frames: int = 128) -> None:
        self.cameras = list(cameras)
        self._frames: deque[_Frame] = deque(maxlen=max_frames)
        self._previous_action: np.ndarray | None = None

    def clear(self) -> None:
        self._frames.clear()
        self._previous_action = None

    def ensure_capacity(self, count: int) -> None:
        """Keep at least ``count`` recent frames (for a server whose history_span exceeds the frame buffer)."""
        if self._frames.maxlen is not None and self._frames.maxlen < count:
            self._frames = deque(self._frames, maxlen=count)

    def record(
        self,
        images: dict[str, np.ndarray],
        ee_position_m: np.ndarray,
        ee_quat_wxyz: np.ndarray,
        gripper_closed_fraction: float,
    ) -> None:
        """Record the frames observed before the next control step, their measured pose and the last command."""
        measured = pose_matrix(ee_position_m, ee_quat_wxyz)
        if self._previous_action is None:
            commanded, gripper_open = measured, float(gripper_closed_fraction < 0.5)
        else:
            poses, opens = action_poses(self._previous_action[None])
            commanded, gripper_open = poses[0], float(opens[0])
        frames = {camera: np.array(images[camera][..., :3], dtype=np.uint8) for camera in self.cameras}
        self._frames.append(_Frame(frames, measured, commanded, gripper_open))

    def executed(self, action: np.ndarray) -> None:
        """The control step about to run; it labels the next recorded frame."""
        self._previous_action = np.asarray(action, dtype=np.float64).reshape(-1)

    def latest(self, count: int) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """The last ``count`` frames per camera (fewer early in an episode), their measured poses and gripper labels."""
        if not self._frames:
            raise RuntimeError("no frame recorded yet")
        frames = list(self._frames)[-count:]
        return (
            {camera: np.stack([frame.images[camera] for frame in frames]) for camera in self.cameras},
            np.stack([frame.measured for frame in frames]),
            np.array([frame.gripper_open for frame in frames], dtype=np.float32),
        )

    def commanded_labels(self, count: int) -> np.ndarray:
        """The targets of the steps that produced the last ``count`` frames (the frames ``latest(count)`` returns; the
        episode's first frame: its measured pose)."""
        if not self._frames:
            raise RuntimeError("no frame recorded yet")
        return np.stack([frame.commanded for frame in list(self._frames)[-count:]])

    def last_poses(self) -> tuple[np.ndarray, np.ndarray]:
        """Measured pose of the latest frame and the target of the step that produced it."""
        if not self._frames:
            raise RuntimeError("no frame recorded yet")
        return self._frames[-1].measured, self._frames[-1].commanded

    def __len__(self) -> int:
        return len(self._frames)


class WorldModelError(ImaginationError):
    pass


class WorldModelServers:
    """Servers published in a registry directory; each request goes to the responsive server with the fewest pending
    requests, and to another one on failure.

    A server runs one rollout at a time and queues the rest, so ``timeout_s`` covers that wait as well. Requests sent
    at once from several threads also count each other's, so that they go to different servers instead of tying at
    the same reported load.

    Entries of protocol ``PROTOCOL`` are used. Each must declare ``"action_source": "command"``, since any server of
    the registry may take any request; a registry with another one is refused.
    """

    def __init__(self, registry: Path, *, timeout_s: float = 3600.0, wait_s: float = 1800.0) -> None:
        self.registry = Path(registry)
        self.timeout_s = timeout_s
        self.wait_s = wait_s
        self._lock = threading.Lock()
        self._in_flight: dict[str, int] = {}

    def _entries(self) -> list[dict[str, Any]]:
        entries = []
        for path in sorted(self.registry.glob("*.json")):
            try:
                entry = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if entry.get("protocol") != PROTOCOL:
                continue
            if entry.get("action_source") != COMMAND:
                raise WorldModelError(f"world model {path.stem} in {self.registry} conditions on "
                                      f"{entry.get('action_source')!r}; this client needs action_source {COMMAND!r}")
            entries.append({**entry, "registry_name": path.stem})
        return entries

    def _request(
        self, entry: dict[str, Any], path: str, body: bytes | memoryview | None = None, timeout: float = 30.0
    ) -> Any:
        url = f"http://{entry['host']}:{entry['port']}{path}"
        request = urllib.request.Request(url, data=body, headers={"X-Token": entry["token"]})
        return urllib.request.urlopen(request, timeout=timeout)

    def server(self, exclude: Sequence[str] = ()) -> dict[str, Any]:
        """The registry entry of the responsive server with the fewest pending requests (ties at random), preferring
        servers not in ``exclude``; waits up to ``wait_s`` for one to appear."""
        deadline = time.monotonic() + self.wait_s
        while True:
            entries = self._entries()
            random.shuffle(entries)
            loads = []
            for entry in entries:
                try:
                    with self._request(entry, "/info", timeout=10) as response:
                        pending = json.load(response).get("pending", 0)
                except (OSError, urllib.error.URLError, json.JSONDecodeError):
                    continue
                name = entry["registry_name"]
                loads.append((name in exclude, pending + self._in_flight.get(name, 0), entry))
            if loads:
                return min(loads, key=lambda load: load[:2])[2]
            if time.monotonic() > deadline:
                raise WorldModelError(f"no world-model server answers in {self.registry}")
            time.sleep(15)

    def imagine(self, arrays: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
        """POST ``arrays`` as an npz archive to ``/imagine`` of the least-loaded server; returns the reply's arrays, the
        server's timing and its registry entry. Faults are retried on other servers; a request the server refuses
        (HTTP 400) is not."""
        buffer = io.BytesIO()
        np.savez(buffer, **arrays)
        body = buffer.getbuffer()  # no copy: an upload of 64 frames from three 720x1280 cameras is about 0.5 GB
        errors: list[str] = []
        failed: list[str] = []
        for _ in range(3):
            with self._lock:  # choose and count the request before another thread chooses
                entry = self.server(exclude=failed)
                name = entry["registry_name"]
                self._in_flight[name] = self._in_flight.get(name, 0) + 1
            try:
                with self._request(entry, "/imagine", body, timeout=self.timeout_s) as response:
                    with np.load(io.BytesIO(response.read()), allow_pickle=False) as data:
                        result = {key: data[key] for key in data.files}
                    timing = json.loads(response.headers.get("X-Timing", "{}"))
                return result, timing, entry
            except urllib.error.HTTPError as error:
                if error.code == 400:  # the request itself is wrong; another server would refuse it too
                    raise WorldModelError(f"world model refused the request: {error.read().decode()}") from error
                errors.append(f"{entry['registry_name']}: HTTP {error.code}")
            except (OSError, http.client.HTTPException, ValueError, zipfile.BadZipFile) as error:
                # connection faults, a reply cut short (IncompleteRead) or one that does not decode
                errors.append(f"{entry['registry_name']}: {type(error).__name__}: {error}")
            finally:
                with self._lock:
                    self._in_flight[name] -= 1
            failed.append(entry["registry_name"])
        raise WorldModelError("world-model requests failed: " + "; ".join(errors))


class WorldModelImaginer:
    """``Imaginer`` that asks a world-model server to roll a plan out from the episode's recent real frames.

    ``frames`` must record the server's cameras; previews show those of ``preview_cameras`` (default: all of them).
    ``calibration`` names a calibration clip of the scene (``robolab_bridge/calibration.py``) every request conditions
    on; the server reads it from the shared file system. ``save_dir`` keeps every whole prediction (the server's canvas
    of all its cameras) as ``<candidate key>.mp4`` for later review; the policy never sees these files.

    Every request also carries the targets that produced the window's frames (``commanded_poses``) and the plan's
    absolute targets (``plan_targets``, ``(n, 4, 4)``); see the module docstring.
    """

    def __init__(
        self,
        servers: WorldModelServers,
        frames: EpisodeFrames,
        preview_cameras: Sequence[str] | None = None,
        calibration: Path | None = None,
        save_dir: Path | None = None,
    ) -> None:
        self.servers = servers
        self.frames = frames
        self.calibration = calibration
        self.save_dir = save_dir
        info = servers.server()
        self.cameras = list(info["cameras"])
        if frames.cameras != self.cameras:
            raise ValueError(f"the server reads cameras {self.cameras}, the episode records {frames.cameras}")
        self.preview_cameras = self.cameras if preview_cameras is None else list(preview_cameras)
        if not self.preview_cameras or set(self.preview_cameras) - set(self.cameras):
            raise ValueError(f"preview cameras {self.preview_cameras} must be among the server's {self.cameras}")
        self.history_span = int(info["history_span"])
        # A server that declares the stride of its sparse history reads only some of the frames (see sent_frames).
        self.frame_stride = int(info.get("frame_stride", 1))
        self.pred_frames_per_round = int(info.get("pred_frames_per_round", 0))
        frames.ensure_capacity(self.history_span + 1)
        self.source = f"world_model:{info['model_name']}"
        self.server_info = {key: value for key, value in info.items() if key != "token"}

    def imagine(self, actions: np.ndarray, *, context_frames: dict[str, np.ndarray], candidate_key: str) -> Imagination:
        # A prediction is not replayed (executions run freely); the key only names its saved video.
        images, poses, gripper = self.frames.latest(self.history_span + 1)
        commanded_poses = self.frames.commanded_labels(self.history_span + 1)  # the targets behind the same frames
        for camera in set(self.cameras) & set(context_frames):
            if not np.array_equal(images[camera][-1], context_frames[camera][..., :3]):
                raise RuntimeError("the last recorded frame is not the observation the plan starts from")
        targets, plan_gripper = action_poses(actions)
        measured, commanded = self.frames.last_poses()
        started = time.monotonic()
        sent = sent_frames(len(poses), len(actions), self.frame_stride, self.pred_frames_per_round)
        reply, timing, _ = self.servers.imagine(
            {
                **{FRAMES_PREFIX + camera: frames[sent] for camera, frames in images.items()},
                **({FRAME_INDICES_KEY: sent} if len(sent) < len(poses) else {}),
                "poses": poses,
                "gripper_open": gripper,
                "plan_poses": targets,
                "plan_gripper_open": plan_gripper,
                **({CALIBRATION_KEY: np.array(str(self.calibration))} if self.calibration is not None else {}),
                COMMANDED_POSES_KEY: commanded_poses,
                PLAN_TARGETS_KEY: targets,
            }
        )
        predicted = {}
        for camera in self.preview_cameras:
            frames = reply.get(FRAMES_PREFIX + camera)
            if frames is None or len(frames) != len(actions):
                count = None if frames is None else len(frames)
                raise WorldModelError(f"world model returned {count} {camera} frames for {len(actions)} actions")
            predicted[camera] = list(frames)
        diagnostics = {
            "request_s": round(time.monotonic() - started, 3),
            "frames_sent": float(len(sent)),
            "frames_in_window": float(len(poses)),
            # How far the arm trailed its last target when the plan started.
            "tracking_lag_cm": round(float(np.linalg.norm(commanded[:3, 3] - measured[:3, 3]) * 100), 3),
            **{f"server_{key}": float(value) for key, value in timing.items()},
        }
        if self.save_dir is not None and "canvas" in reply:
            save_prediction(self.save_dir / f"{candidate_key.replace('/', '_')}.mp4", reply["canvas"])
        return Imagination(predicted, self.source, diagnostics)


def sent_frames(window: int, steps: int, stride: int, frames_per_round: int) -> np.ndarray:
    """Indices of the ``window`` recorded frames a server with a sparse history reads for a ``steps``-step plan.

    SyncWorld conditions round ``r`` (``frames_per_round`` predicted frames each) on the frames ``stride``, ``2 stride``,
    ... before its anchor ``window - 1 + r * frames_per_round``; the recorded ones among them are those congruent to an
    anchor modulo ``stride``, so a one-round plan needs a third of the frames at stride 3. The pose and gripper labels
    are still sent for every frame. ``stride`` 1 (or an unknown round length) sends every frame."""
    if stride <= 1 or frames_per_round <= 0:
        return np.arange(window)
    rounds = max(1, -(-steps // frames_per_round))
    residues = {(window - 1 + r * frames_per_round) % stride for r in range(rounds)}
    return np.array([index for index in range(window) if index % stride in residues])


def save_prediction(path: Path, canvas: np.ndarray, fps: float = 15.0) -> None:
    """Write a predicted ``(T, H, W, 3)`` canvas as an mp4; a failure only warns, since the episode does not need it."""
    try:
        import imageio.v2 as imageio  # in the Isaac env; imported here to keep the module NumPy-only

        path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=8) as writer:
            for frame in canvas:
                writer.append_data(np.ascontiguousarray(frame[..., :3]))
    except Exception as error:  # noqa: BLE001 -- review output must never end an episode
        print(f"[world_model] could not save {path}: {error}", flush=True)


def preview_note(info: dict[str, Any], preview_cameras: Sequence[str]) -> str:
    """The developer-instruction sentence describing world-model previews."""
    sizes = info.get("tiles_wh", {})
    views = ", ".join(
        f"{camera} ({sizes[camera][0]}x{sizes[camera][1]})" if camera in sizes else camera for camera in preview_cameras
    )
    return f" Previews come from a video world model and show only {views}, {info.get('preview', 'as predicted')}."
