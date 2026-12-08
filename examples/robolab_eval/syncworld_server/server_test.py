# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import io
import json
import os
import stat
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from syncworld_server import imaginer, server

CAMS = list(imaginer.DEFAULT_CAMERAS)
ENTRY_KEYS = {"protocol", "host", "port", "token", "model_name", "cameras", "history_span", "tiles_wh", "preview",
              "layout", "camera_roles", "pred_frames_per_round", "frame_stride", "checkpoint", "conditioning", "pid",
              "action_source"}


class StubImaginer:
    model_name = "SyncWorld"
    checkpoint = "/ckpt/SyncWorld"
    cameras = CAMS
    role_of = dict(zip(CAMS, ("tp0", "tp1", "wrist")))
    config = imaginer.ConditioningConfig()

    def conditioning(self):
        return imaginer.expected_conditioning(self.cameras, self.config)

    def imagine(self, arrays):
        if "boom" in arrays:
            raise RuntimeError("exploded")
        if "bad" in arrays:
            raise ValueError("bad request text")
        n = len(arrays["plan_poses"])
        return {"canvas": np.zeros((n, 384, 1536, 3), np.uint8)}, {"total_s": 1.23456}


def test_registry_entry_fields_and_atomic_write(tmp_path):
    entry = server.registry_entry(StubImaginer(), "127.0.0.1", 4321, "abc")
    assert set(entry) == ENTRY_KEYS
    assert entry["protocol"] == "syncworld_imagine_v2" and entry["action_source"] == "command"
    assert entry["history_span"] == 75 and entry["frame_stride"] == 3 and entry["pred_frames_per_round"] == 16
    assert entry["layout"] == "strip" and entry["tiles_wh"] == {c: [512, 384] for c in CAMS}
    assert entry["preview"] == "each cropped to its central 4:3 region" and entry["pid"] == os.getpid()
    path = server.write_registry_entry(tmp_path / "reg", "syncworld_g0", entry)
    assert path == tmp_path / "reg" / "syncworld_g0.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert json.loads(path.read_text()) == entry
    assert not list((tmp_path / "reg").glob("*.tmp"))
    path.write_text("stale")
    server.write_registry_entry(tmp_path / "reg", "syncworld_g0", entry)  # replaces a stale entry
    assert json.loads(path.read_text())["token"] == "abc"


@pytest.fixture
def http_server():
    state = {"lock": threading.Lock(), "gpu": threading.Lock(), "pending": 0, "served": 0}
    httpd = server.Server(("127.0.0.1", 0), server.make_handler(StubImaginer(), "secret", state))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", state
    httpd.shutdown()
    httpd.server_close()


def _call(url, token="secret", body=None):
    request = urllib.request.Request(url, data=body, headers={"X-Token": token})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=10) as response:
            return response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as error:
        return error.code, error.read(), dict(error.headers)


def _npz(**arrays) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def test_http_protocol(http_server):
    url, state = http_server
    assert _call(url + "/info", token="wrong")[0] == 401
    assert _call(url + "/imagine", token="wrong", body=b"x")[0] == 401
    code, body, _ = _call(url + "/info")
    info = json.loads(body)
    assert code == 200 and info["protocol"] == "syncworld_imagine_v2" and info["pending"] == 0
    assert info["model_name"] == StubImaginer.model_name and info["conditioning"]["tier"] == "mv_strip3_512_4x3"
    assert _call(url + "/other")[0] == 404
    assert _call(url + "/other", body=b"x")[0] == 404
    code, body, _ = _call(url + "/imagine", body=b"not an npz")
    assert code == 400 and body.startswith(b"unreadable request")
    code, body, _ = _call(url + "/imagine", body=_npz(bad=np.zeros(1), plan_poses=np.zeros((2, 4, 4))))
    assert (code, body) == (400, b"bad request text")
    code, body, _ = _call(url + "/imagine", body=_npz(boom=np.zeros(1)))
    assert code == 500 and body == b"RuntimeError: exploded"
    code, body, headers = _call(url + "/imagine", body=_npz(plan_poses=np.zeros((3, 4, 4))))
    assert code == 200
    with np.load(io.BytesIO(body), allow_pickle=False) as data:
        assert data["canvas"].shape == (3, 384, 1536, 3)
    timing = json.loads(headers["X-Timing"])
    assert timing["total_s"] == 1.2346 and "queue_s" in timing
    assert state["served"] == 1 and state["pending"] == 0


def test_scrub_torchrun_env(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("MASTER_PORT", "1234")
    monkeypatch.setenv("SOMETHING_ELSE", "1")
    removed = server.scrub_torchrun_env()
    assert removed == ["RANK", "MASTER_PORT"]
    assert "RANK" not in os.environ and os.environ["SOMETHING_ELSE"] == "1"


def test_model_checks():
    class WithScope:
        def generate_samples_from_batch(self, batch, action_null_scope="all", **kwargs):
            pass

    class WithoutScope:
        def generate_samples_from_batch(self, batch, **kwargs):
            pass

    server.check_null_scope_support(WithScope())
    with pytest.raises(RuntimeError, match="no action_null_scope parameter"):
        server.check_null_scope_support(WithoutScope())
    assert server.missing_checkpoint_keys(["net.a", "net.b"], {"net.a": 1, "net.b": 2, "net.c": 3}) == []
    assert server.missing_checkpoint_keys(["net.a", "model.b"], ["net.a"]) == ["model.b"]
    sound = ["net.llm2sound.weight", "net.llm2sound.bias", "net.sound2llm.weight", "net.sound2llm.bias",
             "net.sound_modality_embed"]
    assert server.missing_checkpoint_keys(["net.a", *sound], ["net.a"]) == []


def test_cosmos_location():
    origin = Path(server.check_cosmos_location())
    assert server.REPO_ROOT.resolve() in origin.parents
    assert server.OFFICIAL_EVAL.is_file()


def make_hf_checkpoint(path: Path, shards: int = 2) -> Path:
    """An exported checkpoint skeleton: config.json + index + (empty) shards, keys in the wrapper namespace."""
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    names = [f"model-{i:05d}-of-{shards:05d}.safetensors" for i in range(1, shards + 1)]
    weight_map = {f"model.net.w{i}": names[i % shards] for i in range(4)}
    (path / server.HF_INDEX).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    for name in names:
        (path / name).write_bytes(b"")
    return path


def test_checkpoint_formats_and_keys(tmp_path):
    hf = make_hf_checkpoint(tmp_path / "SyncWorld")
    assert server.checkpoint_format(hf) == "hf"
    assert server.hf_weight_files(hf)[1] == [] and len(server.hf_weight_files(hf)[0]) == 2
    assert server.checkpoint_keys(hf) == ["net.w0", "net.w1", "net.w2", "net.w3"]  # the loaded module's namespace
    (hf / "model-00002-of-00002.safetensors").unlink()
    assert "model-00002-of-00002.safetensors" in server.hf_weight_files(hf)[1][0]
    dcp = tmp_path / "dcp"
    (dcp / "model").mkdir(parents=True)
    assert server.checkpoint_format(dcp) is None
    (dcp / "model" / ".metadata").write_bytes(b"")
    assert server.checkpoint_format(dcp) == "dcp"


def _check_only(entry: Path, argv: list[str]) -> tuple[int, dict, str]:
    probe = ("import runpy, sys; sys.argv = sys.argv[1:]; "
             "code = 0\ntry:\n    runpy.run_path(sys.argv[0], run_name='__main__')\nexcept SystemExit as e:\n"
             "    code = e.code\nprint('TORCH', 'torch' in sys.modules, file=sys.stderr); sys.exit(code)")
    env = {k: v for k, v in os.environ.items() if k not in server.TORCHRUN_VARS}
    env.update(RANK="3", PYTHONDONTWRITEBYTECODE="1")
    run = subprocess.run([sys.executable, "-B", "-c", probe, str(entry), *argv, "--check-only"], capture_output=True,
                         text=True, env=env, timeout=120)
    return run.returncode, json.loads(run.stdout), run.stderr


def test_check_only_prints_config_without_torch(tmp_path):
    ckpt = make_hf_checkpoint(tmp_path / "SyncWorld")
    (tmp_path / "qwen").mkdir()
    (tmp_path / "vae.pth").write_bytes(b"")
    entry = Path(__file__).resolve().parent.parent / "serve_world_model.py"
    argv = ["--registry", str(tmp_path / "reg"), "--checkpoint", str(ckpt), "--vae-path", str(tmp_path / "vae.pth"),
            "--qwen-assets", str(tmp_path / "qwen")]
    code, out, stderr = _check_only(entry, argv)
    assert code == 0, stderr
    assert "TORCH False" in stderr
    assert out["problems"] == [] and out["torchrun_vars_removed"] == ["RANK"]
    assert out["config"]["checkpoint_format"] == "hf"
    assert out["expected_conditioning"]["sampling"] == [5.0, "last", 20, 5.0, 0]
    (ckpt / "model-00001-of-00002.safetensors").unlink()
    code, out, _ = _check_only(entry, argv)
    assert code == 1 and "model-00001-of-00002.safetensors" in out["problems"][0]

    raw = tmp_path / "raw"  # a raw training DCP needs the base config
    (raw / "model").mkdir(parents=True)
    (raw / "model" / ".metadata").write_bytes(b"")
    argv[3] = str(raw)
    code, out, _ = _check_only(entry, argv)
    assert code == 1 and "--base-config-dir" in out["problems"][0]
    (tmp_path / "base" / "model").mkdir(parents=True)
    (tmp_path / "base" / "model" / "config.json").write_text("{}")
    code, out, _ = _check_only(entry, [*argv, "--base-config-dir", str(tmp_path / "base")])
    assert code == 0 and out["config"]["checkpoint_format"] == "dcp", out
    code, out, _ = _check_only(entry, [*argv[:3], str(tmp_path / "qwen"), *argv[4:]])
    assert code == 1 and "neither an exported checkpoint" in out["problems"][0]


def test_failed_model_load_leaves_no_registry_entry(tmp_path):
    """main() with a model load that fails exits with the error and publishes nothing."""
    make_hf_checkpoint(tmp_path / "ckpt")
    (tmp_path / "qwen").mkdir(parents=True)
    (tmp_path / "vae.pth").write_bytes(b"")
    argv = ["--registry", str(tmp_path / "reg"), "--checkpoint", str(tmp_path / "ckpt"), "--vae-path",
            str(tmp_path / "vae.pth"), "--qwen-assets", str(tmp_path / "qwen")]
    probe = ("import sys\nfrom syncworld_server import server\n"
             "def boom(cli):\n"
             "    raise RuntimeError('model load failed')\n"
             "server.load_imaginer = boom\nserver.main(sys.argv[1:])\n")
    env = {k: v for k, v in os.environ.items() if k not in server.TORCHRUN_VARS}
    component = Path(__file__).resolve().parent.parent
    env.update(PYTHONPATH=os.pathsep.join([str(server.REPO_ROOT), str(component)]), PYTHONDONTWRITEBYTECODE="1")
    run = subprocess.run([sys.executable, "-B", "-c", probe, *argv], capture_output=True, text=True, env=env,
                         timeout=120, cwd=component)
    assert run.returncode == 1 and "model load failed" in run.stderr, run.stdout + run.stderr
    assert not (tmp_path / "reg").exists() or not any((tmp_path / "reg").iterdir())
