# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The world-model client's requests to command servers (``syncworld_imagine_v2``, ``"action_source": "command"``).

- (a) Golden requests: scripted episodes previewed against fake servers give /imagine bodies whose SHA-256 digests
  equal recorded regression digests for the same inputs, byte for byte (one table per NumPy version and
  machine).
- (b) Every request holds the window (frames, their measured poses and gripper labels), the plan, and then
  commanded_poses (float64 (L, 4, 4): the target of the step that produced each frame of poses; the episode's first
  frame: its measured pose) and plan_targets (float64 (n, 4, 4): the targets of the plan rows as passed, which are
  also the plan_poses).
- (c) A registry entry that does not condition on commands is refused, also once an imaginer is set up.
"""

import hashlib
import io
import json
import platform
import threading
import zipfile
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from policy_harness import world_model
from policy_harness.geometry import matrix_to_quat_wxyz, quat_to_matrix_wxyz
from policy_harness.world_model import (
    CALIBRATION_KEY,
    COMMAND,
    COMMANDED_POSES_KEY,
    FRAME_INDICES_KEY,
    FRAMES_PREFIX,
    PLAN_TARGETS_KEY,
    PROTOCOL,
    EpisodeFrames,
    WorldModelError,
    WorldModelImaginer,
    WorldModelServers,
    action_poses,
    pose_matrix,
)

pytestmark = [pytest.mark.level(0), pytest.mark.gpus(0)]

COMPONENT_ROOT = Path(__file__).resolve().parents[2]
CAMERAS = ("over_shoulder_left_camera", "over_shoulder_right_camera", "wrist_cam")
# What the SyncWorld server's registry entry states about its window (25 history frames at stride 3, 16 per round).
SYNCWORLD = {"history_span": 75, "frame_stride": 3, "pred_frames_per_round": 16,
             "tiles_wh": {camera: [512, 384] for camera in CAMERAS},
             "preview": "each cropped to its central 4:3 region"}
CLIP = Path("/data/calibration/GrabABagelTask")  # the client only sends the path


def test_the_client_under_test_is_this_checkout():
    # these tests must import the package next to them
    assert Path(world_model.__file__).resolve().parents[1] == COMPONENT_ROOT


# ----------------------------------------------------------------------------------------------- fakes and episodes


class FakeServer:
    """A world-model server on 127.0.0.1 that keeps every POST as sent, ``(path, body bytes)``, and replies like the
    real ones: GET /info {"pending": 0}; /imagine frames__<camera> for every plan row (+ a canvas)."""

    def __init__(self, registry, entry, name="s0", cameras=CAMERAS):
        self.posts = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, body, content_type="application/octet-stream"):
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._send(json.dumps({"pending": 0}).encode(), "application/json")

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                fake.posts.append((self.path, body))
                with np.load(io.BytesIO(body), allow_pickle=False) as data:
                    arrays = {key: data[key] for key in data.files}
                steps = len(arrays["plan_poses"])
                buffer = io.BytesIO()
                np.savez(buffer, canvas=np.zeros((steps, 4, 12, 3), np.uint8),
                         **{FRAMES_PREFIX + c: np.full((steps, 4, 4, 3), i, np.uint8) for i, c in enumerate(cameras)})
                self._send(buffer.getvalue())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        registry.mkdir(parents=True, exist_ok=True)
        self.path = registry / f"{name}.json"
        self.path.write_text(json.dumps({"host": "127.0.0.1", "port": self.server.server_address[1], "token": "t",
                                         "model_name": "fake", "cameras": list(cameras), **entry}))

    def bodies(self, path="/imagine"):
        return [body for where, body in self.posts if where == path]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@dataclass
class Step:
    """One frame of a scripted episode and the absolute-IK row executed after it."""

    images: dict
    position: np.ndarray
    quat: np.ndarray  # wxyz
    closed: float  # measured gripper closure (labels the episode's first frame only)
    joints: np.ndarray  # arm joint positions: never sent, drawn only so the golden digests' random stream stays fixed
    action: np.ndarray  # (x, y, z, qw, qx, qy, qz, gripper), 1 = close


def rotation(yaw, tilt):
    cz, sz, ct, st = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    return rz @ ry @ np.diag([1.0, -1.0, -1.0])  # 180 degrees about x, then tilted about y and turned about z


def episode(n, seed=0, cameras=CAMERAS):
    """``n`` frames: every executed target leads the measured pose by a few mm and degrees and the arm closes 30 % of
    the error per step (it lags its targets, as RoboLab's IK controller does); the gripper closes at frame n // 2."""
    rng = np.random.default_rng(seed)
    position, yaw, tilt = np.array([0.45, 0.02, 0.32]), 0.1, 0.0
    steps = []
    for k in range(n):
        target = position + np.array([0.002, 0.0, -0.001]) + rng.normal(0.0, 0.004, 3)
        t_yaw, t_tilt = yaw + rng.normal(0.0, 0.03), tilt + rng.normal(0.0, 0.02)
        close = 1.0 if k >= n // 2 else 0.0
        images = {c: np.full((6, 8, 3), (7 * k + 50 * i) % 256, np.uint8) for i, c in enumerate(cameras)}
        steps.append(Step(images, position.copy(), matrix_to_quat_wxyz(rotation(yaw, tilt)), 0.8 * close,
                          rng.normal(0.0, 0.5, 7), np.r_[target, matrix_to_quat_wxyz(rotation(t_yaw, t_tilt)), close]))
        position = position + 0.3 * (target - position)
        yaw, tilt = yaw + 0.3 * (t_yaw - yaw), tilt + 0.3 * (t_tilt - tilt)
    return steps


def plan(last, rows):
    """``rows`` absolute rows from the frame ``last`` on, as the astra agent passes them (float32): a move down and
    sideways with a turn about z, closing the gripper for the last quarter."""
    start = quat_to_matrix_wxyz(last.quat)
    out = []
    for i in range(rows):
        turn = rotation(0.02 * (i + 1), 0.0) @ np.diag([1.0, -1.0, -1.0])  # a turn about z
        out.append(np.r_[last.position + (i + 1) * np.array([0.003, -0.002, -0.004]),
                         matrix_to_quat_wxyz(turn @ start), 1.0 if i >= rows * 3 // 4 else 0.0])
    return np.stack(out).astype(np.float32)


def record(frames, step):
    """The frame, then the step executed after it (it labels only the next frame, so a preview requested in between
    sends the same request)."""
    frames.record(step.images, step.position, step.quat, step.closed)
    frames.executed(step.action)


def window_posts(module, root, entry, steps, decisions, rows, *, calibration=None):
    """Every /imagine body ``module``'s client POSTs to a fake command server with registry ``entry`` while the
    scripted episode runs, previewing a ``rows``-row plan once the episode has recorded each count of ``decisions``."""
    registry = root / module.__name__
    server = FakeServer(registry, {"protocol": PROTOCOL, "action_source": COMMAND, **entry})
    try:
        frames = module.EpisodeFrames(list(CAMERAS))
        imaginer = module.WorldModelImaginer(module.WorldModelServers(registry, wait_s=0), frames,
                                             calibration=calibration)
        done = 0
        for count in decisions:
            for step in steps[done:count]:
                record(frames, step)
            done = count
            imaginer.imagine(plan(steps[count - 1], rows), context_frames=dict(steps[count - 1].images),
                             candidate_key=f"d{count}")
        return server.bodies(), imaginer
    finally:
        server.close()


def members(body):
    """The raw .npy bytes of every field of an npz body, in archive order."""
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        return {info.filename.removesuffix(".npy"): archive.read(info) for info in archive.infolist()}


def decode(body):
    with np.load(io.BytesIO(body), allow_pickle=False) as data:  # as syncworld_server/server.py reads a request
        return {key: data[key] for key in data.files}


# name: registry entry, frames, decisions (frames recorded at each preview), plan rows, calibration
WINDOW_CASES = {
    "syncworld": (SYNCWORLD, 140, (1, 30, 76, 77, 140), 16, CLIP),
    "two_rounds": (SYNCWORLD, 120, (20, 120), 32, CLIP),
    "rows_27_no_clip": (SYNCWORLD, 100, (9, 100), 27, None),
    "dense_window": ({"history_span": 12}, 40, (5, 40), 16, None),
}
EPISODE_SEED = 2

# SHA-256 prefixes of every /imagine body the client sends for these cases, per (NumPy major.minor, machine). The
# scripted episodes and the client's pose matrices are floating-point computations whose last bits can differ between
# NumPy builds and CPU architectures, so each platform has its own table; on a platform without one the test is
# skipped and its skip message lists the digests of that platform.
X86_64 = {
    "dense_window": ["c6a99f09782e1c4d", "996ce1fc0b626aee"],
    "rows_27_no_clip": ["5d33cee3920500f6", "39458d5511a97347"],
    "syncworld": ["13bd505fb195010d", "8b03dc65dbdacbb7", "15a5e1be158f3cab", "4a29fbc553017f4a", "54b079d6a1884eb5"],
    "two_rounds": ["3699160986fe40c7", "f3797aa32dbaf7c1"],
}
GOLDEN_BY_PLATFORM = {("1.26", "x86_64"): X86_64, ("2.2", "x86_64"): X86_64}


# ----------------------------------------------------------------------------------------------- (a) golden requests


@pytest.mark.parametrize("case", sorted(WINDOW_CASES))
def test_requests_match_the_recorded_digests(tmp_path, case):
    entry, n, decisions, rows, calibration = WINDOW_CASES[case]
    bodies, _ = window_posts(world_model, tmp_path, entry, episode(n, seed=EPISODE_SEED), decisions, rows,
                             calibration=calibration)
    digests = [hashlib.sha256(body).hexdigest()[:16] for body in bodies]
    here = (".".join(np.__version__.split(".")[:2]), platform.machine())
    if here not in GOLDEN_BY_PLATFORM:
        pytest.skip(f"no golden digests for NumPy {here[0]} on {here[1]} (have {sorted(GOLDEN_BY_PLATFORM)}); "
                    f"{case}: {digests}")
    assert digests == GOLDEN_BY_PLATFORM[here][case]


# ----------------------------------------------------------------------------------------------- (b) request fields


@pytest.mark.parametrize("case", sorted(WINDOW_CASES))
def test_a_request_carries_the_targets_behind_the_frames_and_the_plan(tmp_path, case):
    entry, n, decisions, rows, calibration = WINDOW_CASES[case]
    steps = episode(n, seed=EPISODE_SEED)
    bodies, imaginer = window_posts(world_model, tmp_path, entry, steps, decisions, rows, calibration=calibration)
    assert imaginer.server_info["action_source"] == COMMAND
    assert len(bodies) == len(decisions)
    for count, body in zip(decisions, bodies, strict=True):
        arrays = decode(body)
        length = len(arrays["poses"])
        assert length == min(count, entry["history_span"] + 1)
        assert list(arrays) == [*(FRAMES_PREFIX + camera for camera in CAMERAS),
                                *([FRAME_INDICES_KEY] if FRAME_INDICES_KEY in arrays else []),
                                "poses", "gripper_open", "plan_poses", "plan_gripper_open",
                                *([CALIBRATION_KEY] if calibration is not None else []),
                                COMMANDED_POSES_KEY, PLAN_TARGETS_KEY]
        window = range(count - length, count)
        # every frame is labelled with its measured pose
        assert np.array_equal(arrays["poses"], np.stack([pose_matrix(steps[e].position, steps[e].quat) for e in window]))
        commanded = arrays[COMMANDED_POSES_KEY]
        assert commanded.dtype == np.float64 and commanded.shape == arrays["poses"].shape == (length, 4, 4)
        # episode frame e of the window was produced by the row executed after frame e - 1; frame 0: its measured pose
        expected = [pose_matrix(steps[0].position, steps[0].quat) if e == 0 else
                    action_poses(steps[e - 1].action[None])[0][0] for e in window]
        assert np.array_equal(commanded, np.stack(expected))
        actions = plan(steps[count - 1], rows)
        targets = arrays[PLAN_TARGETS_KEY]
        assert targets.dtype == np.float64 and targets.shape == (rows, 4, 4)
        assert np.array_equal(targets, action_poses(actions)[0])  # the rows as passed
        assert members(body)["plan_poses"] == members(body)[PLAN_TARGETS_KEY]  # byte for byte
        assert (CALIBRATION_KEY in arrays) == (calibration is not None)


# ----------------------------------------------------------------------------------------------- (c) refusals


def test_a_registry_entry_that_does_not_condition_on_commands_is_refused(tmp_path):
    odd = FakeServer(tmp_path / "odd", {"protocol": PROTOCOL, "action_source": "torque", **SYNCWORLD})
    try:
        with pytest.raises(WorldModelError, match=r"s0 in .* conditions on 'torque'; this client needs action_source "
                                                  r"'command'"):
            WorldModelImaginer(WorldModelServers(tmp_path / "odd", wait_s=0), EpisodeFrames(list(CAMERAS)))
    finally:
        odd.close()
    a = FakeServer(tmp_path / "mix", {"protocol": PROTOCOL, "action_source": COMMAND, **SYNCWORLD}, name="a")
    b = FakeServer(tmp_path / "mix", {"protocol": PROTOCOL, **SYNCWORLD}, name="b")  # states no action source
    try:
        with pytest.raises(WorldModelError, match=r"b in .* conditions on None"):
            WorldModelServers(tmp_path / "mix", wait_s=0).server()
    finally:
        a.close()
        b.close()


def test_a_server_that_no_longer_takes_commands_fails_the_next_preview(tmp_path):
    server = FakeServer(tmp_path / "reg", {"protocol": PROTOCOL, "action_source": COMMAND, **SYNCWORLD})
    try:
        frames = EpisodeFrames(list(CAMERAS))
        imaginer = WorldModelImaginer(WorldModelServers(tmp_path / "reg", wait_s=0), frames)
        steps = episode(12)
        for step in steps:
            record(frames, step)
        actions = plan(steps[-1], 16)
        assert imaginer.imagine(actions, context_frames=dict(steps[-1].images), candidate_key="ok").num_steps == 16
        entry = json.loads(server.path.read_text())
        del entry["action_source"]  # the registry now publishes a server of another kind
        server.path.write_text(json.dumps(entry))
        with pytest.raises(WorldModelError, match="s0 in .* conditions on None"):
            imaginer.imagine(actions, context_frames=dict(steps[-1].images), candidate_key="replaced")
        assert len(server.bodies()) == 1  # refused before anything was sent
    finally:
        server.close()
