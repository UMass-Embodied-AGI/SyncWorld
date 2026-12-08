# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""End-to-end `run_eval.py run` with fakes: fake recorder, fake world-model server, fake queue workers."""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

from robolab_eval import calibration, cli, config, envcheck, procs, servers
from robolab_eval.calibration_test import make_clip
from robolab_eval.config import COMPONENT_ROOT, CONFIG_DIR
from robolab_eval.servers_test import FAKE_SERVER, _spec

PROMPT = "fake developer prompt"

FAKE_WORKER = r'''
import json, os, signal, socket, sys, time
from pathlib import Path
sys.path.insert(0, os.environ["FAKE_COMPONENT_ROOT"])
from policy_harness.episode_queue import EpisodeQueue
args = sys.argv[1:]
queue = EpisodeQueue(args[args.index("--queue") + 1])
worker = {"worker_id": args[args.index("--worker-id") + 1], "host": socket.gethostname(), "pid": os.getpid(),
          "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}
def val(argv, opt, default=None):
    return argv[argv.index(opt) + 1] if opt in argv else default
while not queue.stop_requested():
    request = queue.claim(worker)
    if request is None:
        time.sleep(0.1)
        continue
    argv = request["argv"]
    out = Path(val(argv, "--output-dir"))
    task = val(argv, "--task")
    out.mkdir(parents=True, exist_ok=True)
    registry, calib = val(argv, "--world-model-registry"), val(argv, "--world-model-calibration")
    (out / "harness_args.json").write_text(json.dumps({
        "model": val(argv, "--model"), "backend": val(argv, "--backend", "codex"),
        "reasoning_effort": val(argv, "--reasoning-effort"), "imagination": val(argv, "--imagination"),
        "world_model_registry": registry, "world_model_calibration": calib}))
    (out / task).mkdir(exist_ok=True)
    events = [{"event": "episode_start", "developer_instructions": os.environ["FAKE_PROMPT"]},
              {"event": "turn", "session_id": "s", "usage": {"input_tokens": 1000, "output_tokens": 10}}]
    if registry:
        entry = json.loads(sorted(Path(registry).glob("*.json"))[0].read_text())
        entry.pop("token")
        entry["calibration_dir"] = str(Path(calib) / task) if calib else None
        (out / task / "world_model_server.json").write_text(json.dumps(entry))
        events.append({"event": "imagination", "diagnostics": {"server_command": 1.0, "request_s": 40.0,
                                                               "server_calibration": 1.0 if calib else 0.0}})
    trace = out / task / "harness" / f"{task}_00000000" / "trace.jsonl"
    trace.parent.mkdir(parents=True)
    trace.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    success = out.name == "ep01"
    (out / "episode_results.jsonl").write_text(json.dumps({"success": success, "episode_step": 10,
        "timing": {"wall_total_s": 60.0}, "harness_trace_name": f"{task}_00000000"}) + "\n")
    queue.complete(request, [{"success": success}])
sys.exit(0)
'''

FAKE_RECORDER = r'''
import os, shutil, sys
args = sys.argv[1:]
task, root = args[args.index("--task") + 1], args[args.index("--output-root") + 1]
shutil.copytree(os.path.join(os.environ["FAKE_TEMPLATE_ROOT"], task), os.path.join(root, task))
'''


@pytest.fixture
def fake_site(tmp_path, monkeypatch):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "serve_robolab.py").write_text(FAKE_WORKER)
    (scripts / "record_calibration.py").write_text(FAKE_RECORDER)
    server_script = tmp_path / "srv" / "serve_world_model.py"
    server_script.parent.mkdir()
    server_script.write_text(FAKE_SERVER)
    configs = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, configs)
    prefix = hashlib.sha256(PROMPT.encode()).hexdigest()[:16]
    arms = configs / "arms.toml"
    arms.write_text(arms.read_text().replace("6da1516c8b9e4123", prefix).replace("39f57c5b79fcfcef", prefix))
    templates = tmp_path / "templates"
    make_clip(templates / "GrabABagelTask", "GrabABagelTask")
    from robolab_eval.config import load_all

    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(_spec(load_all().models["syncworld-v2"])))
    for key, value in {"FAKE_COMPONENT_ROOT": str(COMPONENT_ROOT), "FAKE_PROMPT": PROMPT, "FAKE_SPEC": str(spec_path),
                       "FAKE_TEMPLATE_ROOT": str(templates)}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(config, "SCRIPTS_DIR", scripts)
    monkeypatch.setattr(servers, "SERVER_SCRIPT", server_script)
    monkeypatch.setattr(envcheck, "gpu_list", lambda: None)
    monkeypatch.setattr(calibration, "_load_stroke_planner", lambda: (lambda clip, seg_len: ([[0, 5]] * 12, None), None))
    site = tmp_path / "site.toml"
    site.write_text("\n".join([
        f'isaac_python = "{sys.executable}"', f'syncworld_python = "{sys.executable}"',
        f'checkpoints_dir = "{tmp_path / "ck"}"', f'vae_path = "{tmp_path / "vae.pth"}"',
        f'qwen_assets_dir = "{tmp_path / "q"}"', f'base_config_dir = "{tmp_path / "bc"}"',
        f'calibration_root = "{tmp_path / "clips"}"', f'runs_root = "{tmp_path / "runs"}"',
        "server_gpus = [0]", "worker_gpus = [0, 1]", "workers_per_gpu = 1", ""]))
    return tmp_path, site, configs


def test_run_end_to_end_with_fakes(fake_site, capsys):
    tmp_path, site, configs = fake_site
    argv = ["run", "--site", str(site), "--config-dir", str(configs), "--arm", "preview-gpt-low", "--arm",
            "nopreview-gpt-low", "--tasks", "GrabABagelTask,RubiksCubeAndBananaTask", "--episodes", "1-2", "--run-dir",
            "e2e", "--stagger-s", "0", "--force-layout", "--server-timeout-s", "60"]
    assert cli.main(argv) == 0, capsys.readouterr()
    run_dir = tmp_path / "runs" / "e2e"
    clip = tmp_path / "clips" / "GrabABagelTask"
    assert (clip / "provenance.json").is_file()  # auto-recorded before any episode was submitted
    assert not (tmp_path / "clips" / "RubiksCubeAndBananaTask").exists()  # null task never recorded
    summary = json.loads((run_dir / "summary" / "summary.json").read_text())
    for arm in summary["arms"].values():
        assert (arm["successes"], arm["n"]) == (2, 4), arm
        assert not arm["integrity_failures"] and not arm["missing"]
    assert not (run_dir / servers.STATE_FILE).exists() and not list((run_dir / "registry").glob("*.json"))
    run_info = json.loads((run_dir / "run.json").read_text())
    assert run_info["outcome"]["reason"] == "complete" and run_info["servers"]
    capsys.readouterr()
    # resume: everything is finished, nothing is submitted again
    assert cli.main(argv) == 0
    assert "submitted 0" in capsys.readouterr().out


# A worker whose episodes never end; on SIGTERM it returns its request to the queue, like scripts/serve_robolab.py.
BLOCKING_WORKER = r"""
import os, signal, socket, sys, time
sys.path.insert(0, os.environ["FAKE_COMPONENT_ROOT"])
from policy_harness.episode_queue import EpisodeQueue
args = sys.argv[1:]
queue = EpisodeQueue(args[args.index("--queue") + 1])
worker = {"worker_id": args[args.index("--worker-id") + 1], "host": socket.gethostname(), "pid": os.getpid()}
current = None
def on_term(signum, frame):
    if current is not None:
        queue.release_after_signal(current, f"worker terminated by signal {signum}")
    os._exit(128 + signum)
signal.signal(signal.SIGTERM, on_term)
with open(os.environ["FAKE_PIDS"], "a") as handle:
    handle.write(f"{os.getpid()}\n")
while not queue.stop_requested():
    current = queue.claim(worker)
    if current is None:
        time.sleep(0.1)
        continue
    while True:
        time.sleep(0.1)
"""

# `run_eval.py run` in its own process, with the fakes of the fixture.
DRIVER = r"""
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from robolab_eval import calibration, cli, config, envcheck, servers
config.SCRIPTS_DIR = Path(sys.argv[2])
servers.SERVER_SCRIPT = Path(sys.argv[3])
envcheck.gpu_list = lambda: None
calibration._load_stroke_planner = lambda: (lambda clip, seg_len: ([[0, 5]] * 12, None), None)
sys.exit(cli.main(sys.argv[4:]))
"""


def _start_blocked_run(fake_site, name, stdout=subprocess.PIPE, **popen_kwargs):
    """Start a run whose two episodes never finish; returns (process, run dir, worker pid file) once both run."""
    tmp_path, site, configs = fake_site
    (tmp_path / "scripts" / "serve_robolab.py").write_text(BLOCKING_WORKER)
    pids = tmp_path / f"{name}_pids.txt"
    argv = ["run", "--site", str(site), "--config-dir", str(configs), "--arm", "preview-gpt-low", "--tasks",
            "GrabABagelTask", "--episodes", "1-2", "--run-dir", name, "--stagger-s", "0", "--force-layout",
            "--server-timeout-s", "60"]
    proc = subprocess.Popen([sys.executable, "-B", "-c", DRIVER, str(COMPONENT_ROOT), str(tmp_path / "scripts"),
                             str(tmp_path / "srv" / "serve_world_model.py"), *argv],
                            env={**os.environ, "FAKE_PIDS": str(pids)}, stdout=stdout,
                            stderr=subprocess.STDOUT, text=True, **popen_kwargs)
    run_dir = tmp_path / "runs" / name
    deadline = time.monotonic() + 120
    while len(list((run_dir / "queue" / "running").glob("*.json"))) < 2:
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            pytest.fail(f"the run did not start its episodes: {proc.communicate()[0]}")
        time.sleep(0.2)
    return proc, run_dir, pids


def _assert_stopped(proc, run_dir, pids, server_pids, out=None):
    if out is None:
        out = proc.communicate(timeout=180)[0]
        assert proc.returncode == 1 and "queue loop ended: interrupted" in out, out
    worker_pids = [int(line) for line in pids.read_text().split()]
    assert worker_pids and not any(procs.pid_alive(pid) for pid in worker_pids + server_pids), out
    assert not (run_dir / servers.STATE_FILE).exists() and not list((run_dir / "registry").glob("*.json"))
    pending = [json.loads(path.read_text()) for path in (run_dir / "queue" / "pending").glob("*.json")]
    assert len(pending) == 2  # both episodes returned to the queue, their attempts given back
    assert [request["attempts"] for request in pending] == [0, 0] and all(r["history"] for r in pending)
    assert not list((run_dir / "queue" / "running").glob("*.json")) and not (run_dir / ".run.lock").exists()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP], ids=["term", "hup"])
def test_run_stops_workers_and_servers_on_signal(fake_site, sig):
    proc, run_dir, pids = _start_blocked_run(fake_site, f"sig_{sig.name.lower()}")
    server_pids = [rec["pid"] for rec in json.loads((run_dir / servers.STATE_FILE).read_text()).values()]
    proc.send_signal(sig)
    _assert_stopped(proc, run_dir, pids, server_pids)


def test_run_stops_every_server_after_a_hangup_with_its_output_piped(fake_site):
    """`run ... 2>&1 | tee run.log` and the terminal closes: the reader of the pipe dies with the same hangup, so every
    later log line fails to write; the cleanup still stops the workers and both servers."""
    tmp_path, site, _ = fake_site
    site.write_text(site.read_text().replace("server_gpus = [0]", "server_gpus = [0, 1]"))
    # the pipeline's reader (tee) in a new process group; the run joins it, as a shell puts a pipeline in one group
    reader = subprocess.Popen([sys.executable, "-c", "import shutil, sys; shutil.copyfileobj(sys.stdin, sys.stdout)"],
                              stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, process_group=0)
    proc, run_dir, pids = _start_blocked_run(fake_site, "hup_pipe", stdout=reader.stdin, process_group=reader.pid)
    reader.stdin.close()
    server_pids = [rec["pid"] for rec in json.loads((run_dir / servers.STATE_FILE).read_text()).values()]
    assert len(server_pids) == 2
    os.killpg(reader.pid, signal.SIGHUP)  # the hangup reaches the run and the reader alike
    assert reader.wait(timeout=30) == -signal.SIGHUP
    assert proc.wait(timeout=180) == 1
    _assert_stopped(proc, run_dir, pids, server_pids, out="(output went to the closed pipe)")


def test_run_keeps_an_ignored_sighup(fake_site):
    """Under nohup (SIGHUP ignored) a closed terminal does not stop the run; SIGTERM still does."""
    proc, run_dir, pids = _start_blocked_run(fake_site, "nohup",
                                             preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN))
    server_pids = [rec["pid"] for rec in json.loads((run_dir / servers.STATE_FILE).read_text()).values()]
    proc.send_signal(signal.SIGHUP)
    time.sleep(2.0)
    assert proc.poll() is None and len(list((run_dir / "queue" / "running").glob("*.json"))) == 2
    proc.send_signal(signal.SIGTERM)
    _assert_stopped(proc, run_dir, pids, server_pids)
