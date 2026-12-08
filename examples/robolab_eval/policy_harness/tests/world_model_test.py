# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from policy_harness.astra import AstraAgent, AstraConfig, Observation, StepHistory
from policy_harness.geometry import quat_to_matrix_wxyz
from policy_harness.llm import PolicyReply
from policy_harness.robolab_bridge.calibration import Sweep, sweep_plan, sweep_targets
from policy_harness.robolab_bridge.options import check_harness_args, harness_parser
from policy_harness.world_model import (
    CALIBRATION_KEY,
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
    preview_note,
    sent_frames,
)

pytestmark = [pytest.mark.level(0), pytest.mark.gpus(0)]
CAMERA = "over_shoulder_left_camera"
RIGHT = "over_shoulder_right_camera"
WRIST = "wrist_cam"
DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # wxyz, 180 degrees about x


def row(x, gripper=0.0):
    return np.array([x, 0.0, 0.3, *DOWN, gripper])


def image(value):
    return np.full((36, 64, 3), value, np.uint8)


def test_action_poses_convert_targets_and_gripper():
    poses, gripper_open = action_poses(np.stack([row(0.4), row(0.41, 1.0)]))
    assert poses.shape == (2, 4, 4)
    np.testing.assert_allclose(poses[1, :3, 3], [0.41, 0.0, 0.3])
    np.testing.assert_allclose(poses[0, :3, :3], np.diag([1.0, -1.0, -1.0]), atol=1e-12)
    assert gripper_open.tolist() == [1.0, 0.0]
    with pytest.raises(ValueError, match="8 values"):
        action_poses(np.zeros((3, 16)))


def views(value, cameras=(CAMERA,)):
    return {camera: image(value + 100 * index) for index, camera in enumerate(cameras)}


def test_frames_are_labelled_with_their_measured_pose_and_the_commanded_gripper():
    frames = EpisodeFrames([CAMERA, WRIST], max_frames=3)
    frames.record(views(0, (CAMERA, WRIST, RIGHT)), np.array([0.39, 0.0, 0.3]), DOWN, 0.02)  # initial: measured state
    frames.executed(row(0.40))
    frames.record(views(1, (CAMERA, WRIST)), np.array([0.395, 0.0, 0.3]), DOWN, 0.02)  # the arm lags its command
    frames.executed(row(0.41, 1.0))
    frames.record(views(2, (CAMERA, WRIST)), np.array([0.40, 0.0, 0.3]), DOWN, 0.3)
    images, poses, gripper = frames.latest(10)
    assert list(images) == [CAMERA, WRIST]  # only the recorded cameras
    assert [int(i[0, 0, 0]) for i in images[CAMERA]] == [0, 1, 2]
    assert [int(i[0, 0, 0]) for i in images[WRIST]] == [100, 101, 102]
    np.testing.assert_allclose(poses[:, 0, 3], [0.39, 0.395, 0.40])  # what the images show
    assert gripper.tolist() == [1.0, 1.0, 0.0]  # the commanded state that produced each frame
    measured, commanded = frames.last_poses()
    assert measured[0, 3] == 0.40 and commanded[0, 3] == 0.41
    frames.executed(row(0.42))
    frames.record(views(3, (CAMERA, WRIST)), np.zeros(3), DOWN, 0.0)
    assert len(frames) == 3 and frames.latest(2)[0][CAMERA][0, 0, 0, 0] == 2
    with pytest.raises(KeyError):
        frames.record(views(5), np.zeros(3), DOWN, 0.0)  # the wrist frame is missing
    frames.clear()
    frames.record(views(4, (CAMERA, WRIST)), np.array([0.5, 0.0, 0.3]), DOWN, 0.9)  # a new episode: measured state
    _, poses, gripper = frames.latest(1)
    assert poses[0, 0, 3] == 0.5 and gripper.tolist() == [0.0]


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def start_episode(self, developer_instructions):
        self.developer = developer_instructions

    def ask(self, prompt, images, schema):
        self.calls.append({"prompt": prompt, "images": [Path(p) for p in images]})
        payload = self.replies.pop(0)
        return PolicyReply(payload, json.dumps(payload), "thread", 0.0)

    def end_episode(self):
        pass


class FakeServer:
    def __init__(
        self,
        registry: Path,
        name="1",
        token="secret",
        history_span=72,
        status=200,
        cameras=(CAMERA,),
        pending=0,
        truncate=False,
        info=None,
        gate=None,
    ):
        self.requests = []
        self.pending = pending
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, body, headers=None):
                self.send_response(code)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                assert self.headers["X-Token"] == token
                self._send(200, json.dumps({"model_name": "fake", "pending": fake.pending}).encode())

            def do_POST(self):
                assert self.headers["X-Token"] == token
                data = np.load(io.BytesIO(self.rfile.read(int(self.headers["Content-Length"]))))
                arrays = {key: data[key] for key in data.files}
                fake.requests.append(arrays)
                if gate is not None:  # hold the reply until every expected request has arrived
                    gate.wait(timeout=10)
                if status != 200:
                    self._send(status, b'{"error": "bad"}')
                    return
                steps = len(arrays["plan_poses"])
                buffer = io.BytesIO()
                tiles = {
                    FRAMES_PREFIX + camera: np.full((steps, 192, 256, 3), 9 + i, np.uint8)
                    for i, camera in enumerate(cameras)
                }
                np.savez(buffer, canvas=np.zeros((steps, 576, 512, 3), np.uint8), **tiles)
                if truncate:  # announce the whole reply, send half of it and hang up
                    body = buffer.getvalue()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body[: len(body) // 2])
                    self.close_connection = True
                    return
                self._send(200, buffer.getvalue(), {"X-Timing": json.dumps({"generate_s": 1.5})})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        registry.mkdir(exist_ok=True)
        entry = {"host": "127.0.0.1", "port": self.server.server_address[1], "token": token, "protocol": PROTOCOL}
        details = {"model_name": "fake", "history_span": history_span, "cameras": list(cameras),
                   "action_source": "command", **(info or {})}
        (registry / f"{name}.json").write_text(json.dumps({**entry, **details}))

    def close(self):
        self.server.shutdown()


@pytest.fixture
def registry(tmp_path):
    return tmp_path / "registry"


def recorded_frames(count, cameras=(CAMERA,)):
    frames = EpisodeFrames(cameras)
    for step in range(count):
        frames.record(views(step, cameras), np.array([0.4, 0.0, 0.3]), DOWN, 0.0)
        frames.executed(row(0.4 + 0.001 * step))
    return frames


def test_imaginer_sends_recent_frames_and_returns_one_camera(registry):
    server = FakeServer(registry, history_span=6)
    try:
        frames = recorded_frames(10)
        imaginer = WorldModelImaginer(WorldModelServers(registry, wait_s=0), frames)
        assert imaginer.source == "world_model:fake" and "token" not in imaginer.server_info
        actions = np.stack([row(0.41 + 0.001 * i, 1.0 if i > 8 else 0.0) for i in range(16)])
        result = imaginer.imagine(actions, context_frames={CAMERA: image(9)}, candidate_key="d001/c1")
        assert list(result.frames) == [CAMERA] and result.num_steps == 16
        assert result.diagnostics["server_generate_s"] == 1.5 and result.diagnostics["frames_sent"] == 7
        sent = server.requests[0]
        frames_sent = sent[FRAMES_PREFIX + CAMERA]
        assert frames_sent.shape == (7, 36, 64, 3) and frames_sent[-1, 0, 0, 0] == 9
        np.testing.assert_allclose(sent["poses"][:, 0, 3], 0.4)  # the measured poses of the frames
        np.testing.assert_array_equal(sent["plan_poses"], action_poses(actions)[0])  # the plan rows' targets
        assert sent["plan_gripper_open"].tolist() == [1.0] * 9 + [0.0] * 7
        assert result.diagnostics["tracking_lag_cm"] == pytest.approx(0.8)  # target 0.408 vs measured 0.4
        with pytest.raises(RuntimeError, match="not the observation"):
            imaginer.imagine(actions, context_frames={CAMERA: image(5)}, candidate_key="d001/c2")
    finally:
        server.close()


def test_imaginer_grows_the_buffer_to_the_server_history_span(registry):
    # A server with history_span 129 reads more frames than the default 128-frame buffer keeps.
    server = FakeServer(registry, history_span=129)
    try:
        frames = recorded_frames(200)
        assert len(frames) == 128
        imaginer = WorldModelImaginer(WorldModelServers(registry, wait_s=0), frames)
        for step in range(200, 210):
            frames.record(views(step, (CAMERA,)), np.array([0.4, 0.0, 0.3]), DOWN, 0.0)
            frames.executed(row(0.4 + 0.001 * step))
        actions = np.stack([row(0.61)] * 16)
        result = imaginer.imagine(actions, context_frames={CAMERA: image(209)}, candidate_key="k")
        assert result.diagnostics["frames_sent"] == 130 and len(frames) == 130  # capacity: history_span + 1
    finally:
        server.close()


def test_multiview_imaginer_sends_every_camera_and_previews_the_shown_ones(registry):
    cameras = (CAMERA, RIGHT, WRIST)
    server = FakeServer(registry, cameras=cameras)
    try:
        frames = recorded_frames(3, cameras)
        servers = WorldModelServers(registry, wait_s=0)
        with pytest.raises(ValueError, match="server reads cameras"):
            WorldModelImaginer(servers, recorded_frames(3))
        with pytest.raises(ValueError, match="preview cameras"):
            WorldModelImaginer(servers, frames, ["head_camera"])
        imaginer = WorldModelImaginer(servers, frames, [CAMERA, WRIST])
        actions = np.stack([row(0.41)] * 16)
        result = imaginer.imagine(actions, context_frames={CAMERA: image(2), WRIST: image(202)}, candidate_key="k")
        assert list(result.frames) == [CAMERA, WRIST] and result.num_steps == 16
        assert result.frames[WRIST][0][0, 0, 0] == 11  # the wrist camera's own tile
        sent = server.requests[0]
        assert {key for key in sent if key.startswith(FRAMES_PREFIX)} == {FRAMES_PREFIX + c for c in cameras}
        assert sent[FRAMES_PREFIX + RIGHT][-1, 0, 0, 0] == 102
        with pytest.raises(RuntimeError, match="not the observation"):
            imaginer.imagine(actions, context_frames={CAMERA: image(2), WRIST: image(2)}, candidate_key="k2")
    finally:
        server.close()


def test_imaginer_saves_each_whole_prediction(registry, tmp_path):
    imageio = pytest.importorskip("imageio.v2")
    cameras = (CAMERA, RIGHT, WRIST)
    server = FakeServer(registry, cameras=cameras)
    try:
        imaginer = WorldModelImaginer(
            WorldModelServers(registry, wait_s=0), recorded_frames(3, cameras), [CAMERA], save_dir=tmp_path / "previews"
        )
        imaginer.imagine(np.stack([row(0.41)] * 16), context_frames={CAMERA: image(2)}, candidate_key="d003/c1")
        saved = tmp_path / "previews" / "d003_c1.mp4"
        assert imageio.mimread(saved)[0].shape == (576, 512, 3) and len(imageio.mimread(saved)) == 16
    finally:
        server.close()


def test_preview_note_names_the_previewed_views():
    info = {"tiles_wh": {CAMERA: [512, 384], WRIST: [256, 192]}, "preview": "each cropped to its central 4:3 region"}
    note = preview_note(info, [CAMERA, WRIST])
    assert f"{CAMERA} (512x384), {WRIST} (256x192)" in note and note.endswith("4:3 region.")


@pytest.mark.parametrize(
    "window, steps, expected",
    [
        (76, 16, list(range(0, 76, 3))),  # one round: the 25 history frames and the current one
        (10, 16, [0, 3, 6, 9]),
        (76, 32, [i for i in range(76) if i % 3 != 2]),  # round 2's anchor is 16 frames later: residue 1 as well
        (1, 16, [0]),
    ],
)
def test_sent_frames_are_those_the_sparse_history_reads(window, steps, expected):
    assert sent_frames(window, steps, 3, 16).tolist() == expected
    assert sent_frames(window, steps, 1, 16).tolist() == list(range(window))


def test_a_strided_server_receives_only_the_frames_it_reads(registry):
    server = FakeServer(registry, history_span=75, info={"frame_stride": 3, "pred_frames_per_round": 16})
    try:
        frames = recorded_frames(80)
        imaginer = WorldModelImaginer(WorldModelServers(registry, wait_s=0), frames)
        actions = np.stack([row(0.41, 0.0)] * 16)
        result = imaginer.imagine(actions, context_frames={CAMERA: image(79)}, candidate_key="d001/c1")
        sent = server.requests[0]
        assert sent[FRAME_INDICES_KEY].tolist() == list(range(0, 76, 3)) and len(sent["poses"]) == 76
        assert sent[FRAMES_PREFIX + CAMERA].shape[0] == 26 and sent[FRAMES_PREFIX + CAMERA][-1, 0, 0, 0] == 79
        assert result.diagnostics["frames_sent"] == 26 and result.diagnostics["frames_in_window"] == 76
    finally:
        server.close()


def test_a_request_holds_the_window_and_the_plan_in_the_protocol_order(registry):
    server = FakeServer(registry, history_span=75, info={"frame_stride": 3, "pred_frames_per_round": 16})
    try:
        frames = recorded_frames(80)
        imaginer = WorldModelImaginer(WorldModelServers(registry, wait_s=0), frames)
        imaginer.imagine(np.stack([row(0.41, 0.0)] * 16), context_frames={CAMERA: image(79)}, candidate_key="d001/c1")
        assert list(server.requests[0]) == [FRAMES_PREFIX + CAMERA, FRAME_INDICES_KEY, "poses", "gripper_open",
                                            "plan_poses", "plan_gripper_open", COMMANDED_POSES_KEY, PLAN_TARGETS_KEY]
    finally:
        server.close()


def test_a_command_server_also_gets_the_targets_behind_the_frames_and_the_plan(registry):
    server = FakeServer(registry, history_span=75,
                        info={"frame_stride": 3, "pred_frames_per_round": 16, "action_source": "command"})
    try:
        frames = recorded_frames(80)
        imaginer = WorldModelImaginer(WorldModelServers(registry, wait_s=0), frames)
        assert imaginer.server_info["action_source"] == "command"
        actions = np.stack([row(0.41 + 0.002 * i, 1.0 if i > 10 else 0.0) for i in range(16)])
        imaginer.imagine(actions, context_frames={CAMERA: image(79)}, candidate_key="d001/c1")
        sent = server.requests[0]
        commanded = sent[COMMANDED_POSES_KEY]
        assert commanded.shape == sent["poses"].shape == (76, 4, 4)
        # frame k of the window (episode frame 4 + k) was produced by the step with target row(0.4 + 0.001 * (3 + k))
        np.testing.assert_allclose(commanded[:, 0, 3], 0.4 + 0.001 * (3 + np.arange(76)))
        np.testing.assert_allclose(sent["poses"][:, 0, 3], 0.4)
        np.testing.assert_allclose(sent[PLAN_TARGETS_KEY], action_poses(actions)[0])
        np.testing.assert_array_equal(sent["plan_poses"], sent[PLAN_TARGETS_KEY])  # the plan's poses: its targets
    finally:
        server.close()


def test_a_command_server_from_the_first_frame_and_other_action_sources(registry):
    server = FakeServer(registry, history_span=75, info={"action_source": "command"})
    try:
        frames = recorded_frames(1)
        imaginer = WorldModelImaginer(WorldModelServers(registry, wait_s=0), frames)
        actions = np.stack([row(0.41, 0.0)] * 16)
        imaginer.imagine(actions, context_frames={CAMERA: image(0)}, candidate_key="d001/c1")
        sent = server.requests[0]
        np.testing.assert_allclose(sent[COMMANDED_POSES_KEY], sent["poses"])   # the first frame: its measured pose
        # Any server of a registry may take any request: one that does not condition on commands is refused, also
        # for an imaginer set up before it appeared.
        for name, source in (("other", "torque"), ("unstated", None)):
            other = FakeServer(registry, name=name, history_span=75, info={"action_source": source})
            if source is None:  # an entry that states no action source
                entry = json.loads((registry / f"{name}.json").read_text())
                del entry["action_source"]
                (registry / f"{name}.json").write_text(json.dumps(entry))
            try:
                with pytest.raises(WorldModelError, match=f"{name} .* conditions on {source!r}; this client needs"):
                    WorldModelImaginer(WorldModelServers(registry, wait_s=0), recorded_frames(1))
                with pytest.raises(WorldModelError, match=f"conditions on {source!r}"):
                    imaginer.imagine(actions, context_frames={CAMERA: image(0)}, candidate_key="d001/c2")
            finally:
                other.close()
                (registry / f"{name}.json").unlink()
        assert len(server.requests) == 1
    finally:
        server.close()


def test_a_reply_cut_short_is_retried_on_another_server(registry):
    """A server that dies mid-reply (IncompleteRead, not an OSError) must not end the episode."""
    good = FakeServer(registry, name="b_good", pending=1)  # busier, so the truncating server is asked first
    bad = FakeServer(registry, name="a_bad", truncate=True)
    try:
        imaginer = WorldModelImaginer(WorldModelServers(registry, wait_s=0), recorded_frames(4))
        actions = np.stack([row(0.41, 0.0)] * 4)
        result = imaginer.imagine(actions, context_frames={CAMERA: image(3)}, candidate_key="d001/c1")
        assert result.num_steps == 4 and len(bad.requests) == 1 and len(good.requests) == 1
    finally:
        good.close()
        bad.close()


def test_bad_request_is_not_retried_and_dead_servers_are_skipped(registry):
    (registry).mkdir()
    dead = {"host": "127.0.0.1", "port": 1, "token": "x", "protocol": PROTOCOL, "model_name": "dead",
            "action_source": "command"}
    (registry / "0.json").write_text(json.dumps({**dead, "history_span": 72}))
    (registry / "old.json").write_text(json.dumps({"host": "127.0.0.1", "port": 2, "protocol": "other"}))
    server = FakeServer(registry, name="1", status=400)
    try:
        servers = WorldModelServers(registry, wait_s=0)
        assert servers.server()["registry_name"] == "1"
        imaginer = WorldModelImaginer(servers, recorded_frames(2))
        with pytest.raises(WorldModelError, match="refused"):
            imaginer.imagine(np.stack([row(0.4)] * 16), context_frames={CAMERA: image(1)}, candidate_key="k")
        assert len(server.requests) == 1
    finally:
        server.close()


def test_requests_sent_at_once_go_to_different_servers(registry):
    gate = threading.Barrier(2)
    first, second = (FakeServer(registry, name=name, gate=gate) for name in ("a", "b"))
    try:
        imaginer = WorldModelImaginer(WorldModelServers(registry, wait_s=0), recorded_frames(4))
        actions = np.stack([row(0.41, 0.0)] * 4)
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(imaginer.imagine, actions, context_frames={CAMERA: image(3)}, candidate_key=f"c{i}")
                       for i in range(2)]
            assert [future.result().num_steps for future in futures] == [4, 4]
        assert len(first.requests) == len(second.requests) == 1  # both report 0 pending: the tie is broken locally
        assert imaginer.servers._in_flight == {"a": 0, "b": 0}
    finally:
        first.close()
        second.close()


def test_requests_go_to_the_least_loaded_server_and_move_on_after_a_failure(registry):
    busy = FakeServer(registry, name="busy", pending=3)
    idle = FakeServer(registry, name="idle", pending=1)
    try:
        servers = WorldModelServers(registry, wait_s=0)
        assert servers.server()["registry_name"] == "idle"
        assert servers.server(exclude=["idle"])["registry_name"] == "busy"
        idle.pending = 5  # chosen per request, not once per worker
        assert servers.server()["registry_name"] == "busy"
    finally:
        busy.close()
        idle.close()
    failing = FakeServer(registry, name="failing", status=500)
    try:
        imaginer = WorldModelImaginer(WorldModelServers(registry, wait_s=0), recorded_frames(2))
        with pytest.raises(WorldModelError, match="failing: HTTP 500"):  # a lone server is retried
            imaginer.imagine(np.stack([row(0.4)] * 16), context_frames={CAMERA: image(1)}, candidate_key="k")
        assert len(failing.requests) == 3
    finally:
        failing.close()


def test_no_server_fails_after_waiting(registry):
    registry.mkdir()
    with pytest.raises(WorldModelError, match="no world-model server"):
        WorldModelServers(registry, wait_s=0).server()


def test_agent_previews_the_world_model_camera_only(tmp_path, registry):
    server = FakeServer(registry)
    try:
        frames = recorded_frames(1)
        imaginer = WorldModelImaginer(WorldModelServers(registry, wait_s=0), frames)
        rows = [[0.4 + 0.005 * (k + 1), 0.0, 0.3, *DOWN, 0.0] for k in range(6)]
        replies = [
            {"decision": "imagine", "candidate_id": None, "actions": rows},
            {"decision": "execute", "candidate_id": "c1", "actions": []},
        ]
        model = ScriptedModel(replies)
        cameras = (CAMERA, WRIST)
        agent = AstraAgent(
            model=model,
            imaginer=imaginer,
            config=AstraConfig(imagination_enabled=True, imagine_block=16),
            cameras=cameras,
            trace_root=tmp_path / "trace",
        )
        agent.start_episode("put the marker in the mug", "episode0")
        images = {CAMERA: image(0), WRIST: image(0)}
        history = StepHistory(cameras)
        history.record(0, images, {"ee_pos": np.array([0.4, 0.0, 0.3]), "ee_quat": DOWN, "gripper_pos": np.zeros(1)})
        observation = Observation(
            images=images, step=0, ee_position_m=np.array([0.4, 0.0, 0.3]), ee_quat_wxyz=DOWN, history=history.sample()
        )
        actions = agent.act(observation)
        assert actions.shape == (6, 8)
        review = model.calls[1]
        assert len(review["images"]) == 2 and "wrist" not in review["prompt"]
        planned = server.requests[0]["plan_poses"][:, :3, 3]  # padded to a whole round with the last row
        np.testing.assert_allclose(planned, np.concatenate([actions[:, :3], np.repeat(actions[-1:, :3], 10, axis=0)]))
    finally:
        server.close()


# A request with the default cameras: the three views the policy expects.
ARGV = ["--task", "MarkerInMugTask", "--output-dir", "/tmp/out"]


def test_options_require_registry_and_gripper_fix():
    def check(*extra):
        check_harness_args(harness_parser().parse_args([*ARGV, *extra]))

    check("--imagination", "world_model", "--world-model-registry", "/tmp/r", "--gripper-fix", "uninstance")
    with pytest.raises(ValueError, match="gripper-fix"):
        check("--imagination", "world_model", "--world-model-registry", "/tmp/r")
    with pytest.raises(ValueError, match="needs --world-model-registry"):
        check("--imagination", "world_model", "--gripper-fix", "uninstance")
    with pytest.raises(ValueError, match="apply only"):
        check("--imagination", "oracle", "--world-model-registry", "/tmp/r")
    with pytest.raises(ValueError, match="apply only"):
        check("--imagination", "none", "--world-model-calibration", "/tmp/c")
    with pytest.raises(ValueError, match="--cameras must be"):
        check("--cameras", "over_shoulder_left_camera", "wrist_cam")
    check("--imagination", "world_model", "--world-model-registry", "/tmp/r", "--gripper-fix", "uninstance",
          "--max-imaginations-per-phase", "3")


def test_requests_name_the_calibration_clip(registry, tmp_path):
    server = FakeServer(registry)
    try:
        imaginer = WorldModelImaginer(WorldModelServers(registry, wait_s=0), recorded_frames(2), calibration=tmp_path)
        imaginer.imagine(np.stack([row(0.4)] * 16), context_frames={CAMERA: image(1)}, candidate_key="k")
        assert str(server.requests[0][CALIBRATION_KEY]) == str(tmp_path)
    finally:
        server.close()


def test_calibration_sweep_moves_each_axis_out_pauses_and_returns():
    start, quat = np.array([0.4, 0.0, 0.3]), DOWN
    sweeps = [Sweep("x", 0.0108), Sweep("yaw", -7.2)]
    rows = sweep_targets(start, quat, sweeps, pause=2)
    assert rows.shape == (2 * (4 + 2 + 4 + 2), 8) and (rows[:, 7] == 0.0).all()  # gripper open throughout
    np.testing.assert_allclose(rows[:12, 0] - start[0], [0.0027, 0.0054, 0.0081, 0.0108, 0.0108, 0.0108,
                                                          0.0081, 0.0054, 0.0027, 0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(rows[:12, 3:7], np.repeat(np.asarray(quat)[None], 12, axis=0))
    yaw = rows[12:]
    np.testing.assert_allclose(yaw[:, :3], np.repeat(start[None], 12, axis=0))
    angles = [np.degrees(2 * np.arccos(np.clip(abs(np.dot(q, quat)), -1, 1))) for q in yaw[:, 3:7]]
    np.testing.assert_allclose(angles, [1.8, 3.6, 5.4, 7.2, 7.2, 7.2, 5.4, 3.6, 1.8, 0, 0, 0], atol=1e-6)
    rotated = quat_to_matrix_wxyz(yaw[3, 3:7]) @ quat_to_matrix_wxyz(quat).T  # the world-frame rotation
    np.testing.assert_allclose(rotated[2, 2], 1.0, atol=1e-9)  # about the world z axis
    assert rotated[1, 0] < 0  # by a negative angle


def test_calibration_plan_follows_the_training_protocol():
    sweeps = sweep_plan(np.random.default_rng(3))
    assert sorted(s.axis for s in sweeps[:3]) == ["x", "y", "z"] and [s.axis for s in sweeps[3:]] == ["pitch", "yaw",
                                                                                                    "roll"]
    assert all(0.03 <= abs(s.amount) <= 0.05 for s in sweeps[:3])
    assert 20 <= abs(sweeps[3].amount) <= 30 and 18 <= abs(sweeps[4].amount) <= 27 and 12 <= abs(sweeps[5].amount) <= 16
    assert {s.amount > 0 for s in sweep_plan(np.random.default_rng(1)) + sweeps} == {True, False}


def test_options_refuse_more_previews_than_one_codex_request_holds():
    def check(*extra):
        check_harness_args(harness_parser().parse_args([*ARGV, "--imagination", "oracle", *extra]))

    check("--max-imaginations-per-decision", "6")  # 3 x 3 observation + 6 x 2 x 3 preview images = 45
    with pytest.raises(ValueError, match="--max-imaginations-per-decision allows at most 6 previews"):
        check("--max-imaginations-per-decision", "7")
    check("--imagination", "none", "--max-imaginations-per-decision", "7")  # no previews: nothing to check
