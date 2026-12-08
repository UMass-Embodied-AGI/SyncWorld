# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The run loop of one task (robolab_bridge.runs): --stop-after-success, resumed runs, --neutral-trace-names, per-run
preview directories, and the client's trace names and the observations it gives the agent."""

import importlib
import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from policy_harness.astra import AstraAgent, AstraConfig, StepHistory
from policy_harness.llm import PolicyReply
from policy_harness.robolab_bridge.runs import neutral_trace_name, run_task
from policy_harness.world_model import PROTOCOL, EpisodeFrames, WorldModelImaginer, WorldModelServers

pytestmark = [pytest.mark.level(0), pytest.mark.gpus(0)]
LEFT, RIGHT, WRIST = "over_shoulder_left_camera", "over_shoulder_right_camera", "wrist_cam"
CAMERAS = (LEFT, RIGHT, WRIST)
DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # wxyz, 180 degrees about x
TASK = "MarkerInMugTask"


def row(x, gripper=0.0):
    return np.array([x, 0.0, 0.3, *DOWN, gripper])


class InfoServer:
    """A ``syncworld_imagine_v2`` world-model server that only answers GET /info and counts POSTs."""

    def __init__(self, registry: Path):
        self.posts = 0
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                body = json.dumps({"pending": 0}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                fake.posts += 1
                self.send_response(500)
                self.end_headers()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        registry.mkdir(parents=True, exist_ok=True)
        (registry / "s0.json").write_text(json.dumps({
            "protocol": PROTOCOL, "host": "127.0.0.1", "port": self.server.server_address[1], "token": "t",
            "model_name": "fake", "cameras": list(CAMERAS), "history_span": 12, "action_source": "command"}))

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class FakeEnv:
    """RoboLab's environment as the run loop sees it: the result of the last episode and its reset."""

    def __init__(self, log):
        self.log = log
        self.success = None

    def get_env_results(self):
        return [{"env_id": 0, "success": self.success, "step": 7}]

    def reset_eval_state(self):
        self.log.append("reset")
        self.success = None


class FakeClient:
    trace_name = None


class Loop:
    """Stand-ins for run_episode / summarize_run / get_run_data around run_task, with a log of the calls."""

    def __init__(self, outcomes, imaginer=None, done=None):
        self.log = []
        self.env = FakeEnv(self.log)
        self.client = FakeClient()
        self.outcomes = list(outcomes)
        self.imaginer = imaginer
        self.trace_names, self.fields = [], []
        self.results = list(done or [])

    def play(self, run_idx):
        self.log.append(f"play {run_idx}")
        self.trace_names.append(self.client.trace_name)
        self.env.success = self.outcomes[run_idx]
        return [{"env_id": 0, "success": self.outcomes[run_idx], "step": 7}], ["msgs"], {"t": 1.0}

    def summarize(self, *, run_idx, env_results, msgs, timing, extra_fields, episode_results):
        assert env_results[0]["success"] == self.outcomes[run_idx] and msgs == ["msgs"] and timing == {"t": 1.0}
        self.log.append(f"summarize {run_idx}")
        self.fields.append(extra_fields)
        return [*episode_results, {"env_name": TASK, "episode": run_idx, "success": env_results[0]["success"]}]

    @staticmethod
    def get_run_data(*, episode_results, env_name, episode):
        return next((r for r in episode_results if r["env_name"] == env_name and r["episode"] == episode), None)

    def run(self, tmp_path, num_runs, **options):
        messages = []
        results = run_task(
            task_env=TASK, num_runs=num_runs, env=self.env, client=self.client, imaginer=self.imaginer,
            scene_output_dir=tmp_path / TASK, episode_results=self.results, get_run_data=self.get_run_data,
            play=self.play, summarize=self.summarize, extra_fields=lambda: {"harness_backend": "codex"},
            log=messages.append, **options,
        )
        return results, messages


def test_stop_after_success_ends_the_task_after_the_first_successful_run(tmp_path):
    loop = Loop([False, True, True])
    results, messages = loop.run(tmp_path, 3, stop_after_success=True)
    assert loop.log == ["play 0", "summarize 0", "reset", "play 1", "summarize 1", "reset"]
    assert [r["episode"] for r in results] == [0, 1] and "--stop-after-success ends the task" in messages[-1]
    loop = Loop([True, False])
    loop.run(tmp_path, 2, stop_after_success=True)
    assert loop.log == ["play 0", "summarize 0", "reset"]
    loop = Loop([True, True, False])  # without the flag every run is played
    results, _ = loop.run(tmp_path, 3)
    assert [r["episode"] for r in results] == [0, 1, 2]
    loop = Loop([None, True])  # an episode without a recorded outcome did not succeed
    loop.run(tmp_path, 2, stop_after_success=True)
    assert loop.log[-3:] == ["play 1", "summarize 1", "reset"]


def test_runs_done_earlier_are_skipped_and_a_recorded_success_stops_the_task(tmp_path):
    done = [{"env_name": TASK, "episode": 0, "success": True}]
    loop = Loop([False, False], done=done)
    results, messages = loop.run(tmp_path, 2, stop_after_success=True)
    assert loop.log == [] and results == done and "already done" in messages[0]
    loop = Loop([False, True], done=[{"env_name": TASK, "episode": 0, "success": False}])
    results, _ = loop.run(tmp_path, 2, stop_after_success=True)
    assert loop.log == ["play 1", "summarize 1", "reset"] and len(results) == 2
    loop = Loop([False, True], done=done)
    loop.run(tmp_path, 2)  # without the flag the remaining runs are played
    assert loop.log == ["play 1", "summarize 1", "reset"]


def test_neutral_trace_names_hide_the_run_index_and_are_recorded(tmp_path):
    loop = Loop([False, False, False])
    loop.run(tmp_path, 3, neutral_trace_names=True)
    assert all(re.fullmatch(rf"{TASK}_[0-9a-f]{{8}}", name) for name in loop.trace_names)
    assert len(set(loop.trace_names)) == 3
    assert [fields["harness_trace_name"] for fields in loop.fields] == loop.trace_names
    assert all(fields["harness_backend"] == "codex" for fields in loop.fields)
    loop = Loop([False])
    loop.client.trace_name = "stale"
    loop.run(tmp_path, 1)
    assert loop.trace_names == [None] and loop.fields == [{"harness_backend": "codex"}]


def test_a_neutral_name_is_not_one_already_used(tmp_path, monkeypatch):
    (tmp_path / f"{TASK}_00000000").mkdir()
    draws = iter(["00000000", "0badcafe"])
    monkeypatch.setattr("policy_harness.robolab_bridge.runs.secrets.token_hex", lambda n: next(draws))
    assert neutral_trace_name(TASK, tmp_path) == f"{TASK}_0badcafe"


def test_world_model_runs_keep_their_fields_and_save_previews_per_run(tmp_path):
    server = InfoServer(tmp_path / "registry")
    try:
        frames = EpisodeFrames(list(CAMERAS))
        imaginer = WorldModelImaginer(WorldModelServers(tmp_path / "registry", wait_s=0), frames)
        loop = Loop([False, True], imaginer)
        loop.run(tmp_path, 2)
        assert loop.fields == [{"harness_backend": "codex"}] * 2 and server.posts == 0
        assert imaginer.save_dir == tmp_path / TASK / "world_model_previews" / "run1"  # per-run preview videos
        assert loop.log == ["play 0", "summarize 0", "reset", "play 1", "summarize 1", "reset"]
    finally:
        server.close()


# ----------------------------------------------------------------------------------------------- client


@pytest.fixture
def client_class(monkeypatch):
    """HarnessClient (needs an importable RoboLab: skipped without one); harness modules imported on the way are
    dropped again so that other tests import them afresh."""
    robolab = os.environ.get("ROBOLAB_DIR")
    if robolab:
        monkeypatch.syspath_prepend(robolab)
    try:
        importlib.import_module("robolab.eval")
    except Exception as error:  # noqa: BLE001 -- RoboLab or Isaac Lab missing or not importable without the app
        pytest.skip(f"robolab.eval is not importable here: {type(error).__name__}: {error}")
    before = set(sys.modules)
    yield importlib.import_module("policy_harness.robolab_bridge.client").HarnessClient
    for name in set(sys.modules) - before:
        if name.startswith("policy_harness.robolab_bridge."):
            del sys.modules[name]


class RecordingAgent:
    trace = None
    committed_candidate = None

    def __init__(self):
        self.names = []

    def start_episode(self, instruction, episode_name):
        self.names.append(episode_name)
        self.trace = object()

    def act(self, request):
        return np.stack([row(0.4)] * 3)

    def end_episode(self):
        self.trace = None


def raw_observation():
    return {
        "image_obs": {camera: np.zeros((1, 12, 16, 3), np.uint8) for camera in CAMERAS},
        "proprio_obs": {"ee_pos": np.array([[0.4, 0.0, 0.3]]), "ee_quat": np.array([[0.0, 1.0, 0.0, 0.0]]),
                        "gripper_pos": np.zeros((1, 1)), "arm_joint_pos": np.zeros((1, 7))},
    }


def test_the_client_names_the_trace_as_the_runner_says(client_class):
    agent = RecordingAgent()
    client = client_class(agent, cameras=list(CAMERAS), episode_prefix=TASK, history=StepHistory(CAMERAS))
    for index, name in enumerate([None, f"{TASK}_0badcafe"]):
        client.trace_name = name
        client.begin_episode(index + 3)
        client.infer(raw_observation(), "put the marker in the mug")
        client.reset()
    assert agent.names == [f"{TASK}_run3", f"{TASK}_0badcafe"]


class RowsModel:
    """A policy that answers each decision with the next chunk of rows."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.calls = []

    def start_episode(self, developer_instructions):
        pass

    def ask(self, prompt, images, schema):
        self.calls.append((prompt, len(images)))
        payload = {"actions": self.chunks.pop(0)}
        return PolicyReply(payload, json.dumps(payload), None, 0.0)

    def end_episode(self):
        pass


def test_the_client_gives_the_agent_its_step_history_and_runs_each_chunk_out(client_class, tmp_path):
    model = RowsModel([[row(0.4 + 0.005 * k).tolist() for k in range(1, 5)], [row(0.42).tolist()] * 3])
    agent = AstraAgent(model=model, imaginer=None, config=AstraConfig(), cameras=CAMERAS, trace_root=tmp_path)
    client = client_class(agent, cameras=list(CAMERAS), episode_prefix=TASK, history=StepHistory(CAMERAS))
    client.begin_episode(0)
    actions = [client.infer(raw_observation(), "put the marker in the mug")["action"] for _ in range(7)]
    client.reset()
    assert [images for _, images in model.calls] == [9, 9]  # decisions at steps 0 and 4: t-14, t-7 and t of 3 views
    assert "Observation 3 (t, current)" in model.calls[1][0]
    executed_x = [action[0] for action in actions]  # the second chunk starts after the first one's 4 rows
    np.testing.assert_allclose(executed_x, [0.405, 0.41, 0.415, 0.42, 0.42, 0.42, 0.42], atol=1e-6)
