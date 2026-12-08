# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Server start / registry wait / GET /info verification / stop, with a fake server script."""

import json
import sys

import pytest

from robolab_eval import procs, servers
from robolab_eval.config import load_all

FAKE_SERVER = r'''
import json, os, signal, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args = sys.argv[1:]
registry = args[args.index("--registry") + 1]
name = args[args.index("--name") + 1]
spec = json.load(open(os.environ["FAKE_SPEC"]))
if spec.get("die"):
    sys.exit(3)
token = "secret-token"
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        if self.headers.get("X-Token") != token:
            self.send_response(401); self.end_headers(); return
        body = json.dumps({"pending": 0, "served": 0, "model_name": spec["entry"]["model_name"],
                           "protocol": spec["entry"]["protocol"], "conditioning": spec["info_conditioning"]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(body)
server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
entry = dict(spec["entry"], host="127.0.0.1", port=server.server_address[1], token=token, pid=os.getpid())
path = os.path.join(registry, name + ".json")
def bye(signum, frame):
    try:
        os.unlink(path)
    finally:
        os._exit(0)
signal.signal(signal.SIGTERM, bye)
tmp = path + ".tmp"
with open(tmp, "w") as handle:
    json.dump(entry, handle)
os.chmod(tmp, 0o600)
os.replace(tmp, path)
server.serve_forever()
'''


@pytest.fixture(scope="module")
def model():
    return load_all().models["syncworld-v2"]


def _spec(model, **overrides):
    cond = servers.expected_conditioning(model)
    entry = {"protocol": "syncworld_imagine_v2", "model_name": model.checkpoint_dirname, "cameras": list(model.cameras),
             "history_span": 75, "layout": "strip", "pred_frames_per_round": 16, "frame_stride": 3,
             "action_source": "command", "checkpoint": f"/models/{model.checkpoint_dirname}", "conditioning": cond}
    spec = {"entry": entry, "info_conditioning": cond}
    spec.update(overrides)
    return spec


def _manager(tmp_path, model, spec, gpus=(0,)):
    script = tmp_path / "serve_world_model.py"
    script.write_text(FAKE_SERVER)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec))
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    registry = run_dir / "registry"
    manager = servers.ServerManager(run_dir=run_dir, registry=registry, log_dir=run_dir / "logs", model=model)
    for gpu in gpus:
        manager.commands[gpu] = [sys.executable, "-B", str(script), "--registry", str(registry), "--name",
                                 servers.server_name(gpu)]
        manager.envs[gpu] = procs.child_env({"FAKE_SPEC": str(spec_path)})
    return manager


def test_start_verify_stop(tmp_path, model):
    manager = _manager(tmp_path, model, _spec(model), gpus=(0, 1))
    registry = manager.registry
    registry.mkdir(parents=True)
    (registry / "sw_g0.json").write_text(json.dumps({"pid": 1}))  # stale entry: must be removed, not trusted
    manager.start(log=lambda m: None)
    try:
        ready = manager.wait_ready(30.0, log=lambda m: None, poll_s=0.1)
        assert sorted(ready) == [0, 1]
        assert "token" not in ready[0]["entry"] and ready[0]["info"]["model_name"] == model.checkpoint_dirname
        assert oct(registry.stat().st_mode & 0o777) == "0o700"
        assert json.loads((tmp_path / "run" / servers.STATE_FILE).read_text())["0"]["pid"] == manager.procs[0].pid
    finally:
        manager.stop(grace_s=10.0, log=lambda m: None)
    assert not list(registry.glob("*.json"))
    assert all(proc.poll() is not None for proc in manager.procs.values())


def test_stop_stops_every_server_although_logging_fails(tmp_path, model):
    manager = _manager(tmp_path, model, _spec(model), gpus=(0, 1))
    manager.start(log=lambda m: None)
    manager.wait_ready(30.0, log=lambda m: None, poll_s=0.1)

    def closed_terminal(message):
        raise BrokenPipeError(32, "Broken pipe")

    with pytest.raises(BrokenPipeError):
        manager.stop(grace_s=10.0, log=closed_terminal)
    assert all(proc.poll() is not None for proc in manager.procs.values())
    assert not list(manager.registry.glob("*.json")) and not (tmp_path / "run" / servers.STATE_FILE).exists()


@pytest.mark.parametrize("mutate,message", [
    (lambda s: s["info_conditioning"].update(sampling=[5.0, "all", 20, 5.0, 0]), "sampling"),
    (lambda s: s["entry"].update(model_name="other-ckpt"), "model_name"),
    (lambda s: s["entry"].update(action_source="pose"), "action_source"),
    (lambda s: s["info_conditioning"]["commands"].update(command_module_sha256="0" * 64), "command_module_sha256"),
])
def test_mismatch_is_refused(tmp_path, model, mutate, message):
    spec = _spec(model)
    mutate(spec)
    manager = _manager(tmp_path, model, spec)
    manager.start(log=lambda m: None)
    try:
        with pytest.raises(servers.ServerError, match=message):
            manager.wait_ready(30.0, log=lambda m: None, poll_s=0.1)
    finally:
        manager.stop(grace_s=10.0, log=lambda m: None)


def test_server_dying_during_startup(tmp_path, model):
    manager = _manager(tmp_path, model, _spec(model, die=True))
    manager.start(log=lambda m: None)
    try:
        with pytest.raises(servers.ServerError, match="exited with 3"):
            manager.wait_ready(30.0, log=lambda m: None, poll_s=0.1)
    finally:
        manager.stop(grace_s=5.0, log=lambda m: None)


def test_stop_recorded_detached(tmp_path, model):
    manager = _manager(tmp_path, model, _spec(model))
    manager.start(log=lambda m: None)
    manager.wait_ready(30.0, log=lambda m: None, poll_s=0.1)
    proc = manager.procs[0]
    assert servers.stop_recorded(tmp_path / "run", grace_s=10.0, log=lambda m: None) == 1
    assert proc.wait(10) is not None
    assert not (tmp_path / "run" / servers.STATE_FILE).exists()
    assert servers.stop_recorded(tmp_path / "run", log=lambda m: None) == 0


def test_server_command_flags(model):
    from robolab_eval.config import Site

    site = Site(values={"syncworld_python": "/py", "checkpoints_dir": "/ck", "vae_path": "/v.pth",
                        "qwen_assets_dir": "/q"})
    cmd = servers.server_command(site, model, servers.Path("/run/registry"), 3)
    assert cmd[:3] == ["/py", "-B", str(servers.SERVER_SCRIPT)]
    assert "--base-config-dir" not in cmd  # the exported checkpoint holds its config
    raw = servers.server_command(Site(values={**site.values, "base_config_dir": "/bc"}), model,
                                 servers.Path("/run/registry"), 3)
    assert raw[-2:] == ["--base-config-dir", "/bc"]
    joined = " ".join(cmd)
    assert f"--checkpoint /ck/{model.checkpoint_dirname}" in joined and "--name sw_g3" in joined
    assert "--num-steps 20" in joined and "--command-calibration clip" in joined and "--seed 0" in joined
    env = servers.server_env(3)
    assert env["CUDA_VISIBLE_DEVICES"] == "3" and env["PYTHONNOUSERSITE"] == "1"
    assert "127.0.0.1" in env["NO_PROXY"] and "RANK" not in env


def test_diff_records():
    assert servers.diff_records({"a": [1, 2], "b": {"c": 1.0}}, {"a": (1, 2), "b": {"c": 1}}) == []
    assert servers.diff_records({"a": 1}, {"a": 2, "x": 0}) == ["a: expected 1, got 2", "x: unexpected value 0"]
