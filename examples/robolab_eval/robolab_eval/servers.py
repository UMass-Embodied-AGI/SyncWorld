# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""World-model servers: one per server GPU, registered in ``<run>/registry``, verified via ``GET /info``."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import signal
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from robolab_eval import procs
from robolab_eval.config import COMPONENT_ROOT, REPO_ROOT, ModelConfig, Site

SERVER_SCRIPT = COMPONENT_ROOT / "serve_world_model.py"
# The training code's command conversion the server imports; its sha256 is part of the conditioning record.
COMMAND_ACTIONS = REPO_ROOT / "cosmos_framework" / "data" / "vfm" / "action" / "command_actions.py"
STATE_FILE = "servers.json"


class ServerError(RuntimeError):
    pass


def server_name(gpu: int) -> str:
    return f"sw_g{gpu}"


def expected_conditioning(model: ModelConfig, command_actions: Path = COMMAND_ACTIONS) -> dict[str, Any]:
    """The frozen conditioning record of ``model`` plus command_module_sha256 of ``command_actions``."""
    cond = copy.deepcopy(model.expected_conditioning)
    if command_actions.is_file():
        cond.setdefault("commands", {})["command_module_sha256"] = hashlib.sha256(command_actions.read_bytes()).hexdigest()
    return cond


def _norm(value: Any) -> Any:
    """JSON round trip, so tuples/lists and int/float spellings compare like the on-disk records."""
    return json.loads(json.dumps(value))


def diff_records(expected: dict[str, Any], got: dict[str, Any], prefix: str = "") -> list[str]:
    """Exact comparison of two JSON-like records; lists the differing / missing / extra keys."""
    expected, got = _norm(expected), _norm(got)
    out = []
    for key in sorted(set(expected) | set(got)):
        where = f"{prefix}{key}"
        if key not in got:
            out.append(f"{where}: missing (expected {expected[key]!r})")
        elif key not in expected:
            out.append(f"{where}: unexpected value {got[key]!r}")
        elif isinstance(expected[key], dict) and isinstance(got[key], dict):
            out += diff_records(expected[key], got[key], f"{where}.")
        elif expected[key] != got[key]:
            out.append(f"{where}: expected {expected[key]!r}, got {got[key]!r}")
    return out


def check_conditioning(model: ModelConfig, got: dict[str, Any] | None, *,
                       command_actions: Path = COMMAND_ACTIONS) -> list[str]:
    if not isinstance(got, dict):
        return ["conditioning: missing"]
    expected = expected_conditioning(model, command_actions)
    if "command_module_sha256" not in expected.get("commands", {}):
        got = copy.deepcopy(got)
        got.get("commands", {}).pop("command_module_sha256", None)  # the file is absent: not checkable here
    return diff_records(expected, got)


def check_entry(model: ModelConfig, entry: dict[str, Any], *, command_actions: Path = COMMAND_ACTIONS) -> list[str]:
    """Registry-entry problems against the model config (identity, protocol, mode, conditioning)."""
    bad = []
    for key, want in model.expected_registry.items():
        if _norm(entry.get(key)) != _norm(want):
            bad.append(f"{key}: expected {want!r}, got {entry.get(key)!r}")
    if entry.get("model_name") != model.checkpoint_dirname:
        bad.append(f"model_name: expected {model.checkpoint_dirname!r}, got {entry.get('model_name')!r}")
    ckpt = entry.get("checkpoint")
    if ckpt and Path(str(ckpt)).name != model.checkpoint_dirname:
        bad.append(f"checkpoint dir: expected .../{model.checkpoint_dirname}, got {ckpt!r}")
    if list(entry.get("cameras") or []) != list(model.cameras):
        bad.append(f"cameras: expected {list(model.cameras)}, got {entry.get('cameras')!r}")
    for key in ("token", "host", "port"):
        if not entry.get(key):
            bad.append(f"{key}: missing")
    bad += check_conditioning(model, entry.get("conditioning"), command_actions=command_actions)
    return bad


def get_info(entry: dict[str, Any], timeout_s: float = 60.0) -> dict[str, Any]:
    """``GET /info`` of a registered server (direct connection, no proxy)."""
    request = urllib.request.Request(f"http://{entry['host']}:{entry['port']}/info",
                                     headers={"X-Token": str(entry["token"])})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout_s) as response:
        return json.loads(response.read())


def read_entry(registry: Path, name: str) -> dict[str, Any] | None:
    try:
        return json.loads((registry / f"{name}.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def verify_server(model: ModelConfig, entry: dict[str, Any], *, command_actions: Path = COMMAND_ACTIONS) -> dict[str, Any]:
    """Check the registry entry and the live /info; raises ServerError with every problem found."""
    bad = check_entry(model, entry, command_actions=command_actions)
    try:
        live = get_info(entry)
    except Exception as error:  # URLError, timeouts, bad JSON
        raise ServerError(f"GET /info failed for {entry.get('host')}:{entry.get('port')}: {error}") from error
    if live.get("model_name") != model.checkpoint_dirname:
        bad.append(f"/info model_name: expected {model.checkpoint_dirname!r}, got {live.get('model_name')!r}")
    if live.get("protocol") != model.expected_registry.get("protocol"):
        bad.append(f"/info protocol: got {live.get('protocol')!r}")
    bad += [f"/info {item}" for item in check_conditioning(model, live.get("conditioning"),
                                                             command_actions=command_actions)]
    if bad:
        raise ServerError("server does not run the expected model/settings: " + "; ".join(bad))
    return live


# ------------------------------------------------------------------------------------------------ processes
def server_command(site: Site, model: ModelConfig, registry: Path, gpu: int, *,
                   script: Path | None = None) -> list[str]:
    cmd = [
        str(site.path("syncworld_python")), "-B", str(script or SERVER_SCRIPT), "--registry", str(registry), "--name", server_name(gpu),
        "--checkpoint", str(site.path("checkpoints_dir") / model.checkpoint_dirname),
        "--vae-path", str(site.path("vae_path")),
        "--qwen-assets", str(site.path("qwen_assets_dir")), "--num-steps", str(model.num_steps),
        "--seed", str(model.seed), "--command-calibration", model.command_calibration,
    ]
    base_config = site.opt_path("base_config_dir")  # raw training DCP checkpoints only
    return cmd + (["--base-config-dir", str(base_config)] if base_config is not None else [])


def server_env(gpu: int) -> dict[str, str]:
    return procs.child_env({"CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONNOUSERSITE": "1", "PYTHONPATH": str(REPO_ROOT)})


def _proc_start_ticks(pid: int) -> int | None:
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


@dataclass
class ServerManager:
    """Spawns and stops the servers of one run; state in ``<run>/servers.json`` for later ``stop-servers``."""

    run_dir: Path
    registry: Path
    log_dir: Path
    model: ModelConfig
    commands: dict[int, list[str]] = field(default_factory=dict)
    envs: dict[int, dict[str, str]] = field(default_factory=dict)
    procs: dict[int, Any] = field(default_factory=dict)
    command_actions: Path | None = None

    def __post_init__(self) -> None:
        self.command_actions = self.command_actions or COMMAND_ACTIONS

    def start(self, log=print) -> None:
        self.registry.mkdir(parents=True, exist_ok=True)
        os.chmod(self.registry, 0o700)
        for gpu, cmd in self.commands.items():
            (self.registry / f"{server_name(gpu)}.json").unlink(missing_ok=True)  # a stale entry would look ready
            proc = procs.spawn(cmd, env=self.envs.get(gpu) or server_env(gpu),
                               log_path=self.log_dir / f"{server_name(gpu)}.log")
            self.procs[gpu] = proc
            log(f"[servers] {server_name(gpu)}: pid {proc.pid} on GPU {gpu}")
        self._write_state()

    def _write_state(self) -> None:
        state = {
            str(gpu): {"pid": proc.pid, "start_ticks": _proc_start_ticks(proc.pid), "name": server_name(gpu),
                       "registry": str(self.registry), "cmd": self.commands[gpu]}
            for gpu, proc in self.procs.items()
        }
        (self.run_dir / STATE_FILE).write_text(json.dumps(state, indent=1) + "\n")

    def wait_ready(self, timeout_s: float = 1800.0, *, stop=None, log=print, poll_s: float = 2.0) -> dict[int, dict]:
        """Wait for every entry written by OUR pid, then verify entry + /info. Raises ServerError."""
        deadline = time.monotonic() + timeout_s
        ready: dict[int, dict] = {}
        while len(ready) < len(self.procs):
            for gpu, proc in self.procs.items():
                if gpu in ready:
                    continue
                if proc.poll() is not None:
                    raise ServerError(f"{server_name(gpu)} exited with {proc.returncode} during start-up "
                                      f"(see {self.log_dir / (server_name(gpu) + '.log')})")
                entry = read_entry(self.registry, server_name(gpu))
                if entry is not None and entry.get("pid") == proc.pid:
                    live = verify_server(self.model, entry, command_actions=self.command_actions)
                    ready[gpu] = {"entry": {k: v for k, v in entry.items() if k != "token"}, "info": live}
                    log(f"[servers] {server_name(gpu)}: ready on {entry['host']}:{entry['port']} (verified)")
            if len(ready) == len(self.procs):
                break
            if time.monotonic() > deadline:
                missing = sorted(set(self.procs) - set(ready))
                raise ServerError(f"servers on GPU(s) {missing} not ready after {timeout_s:.0f} s")
            if stop is not None and stop.is_set():
                raise ServerError("interrupted while waiting for servers")
            time.sleep(poll_s)
        return ready

    def alive(self) -> dict[int, bool]:
        return {gpu: proc.poll() is None for gpu, proc in self.procs.items()}

    def stop(self, grace_s: float = 60.0, log=print) -> None:
        """Stop every server, then report: a failing ``log`` (e.g. after a hangup) cannot leave a server running."""
        codes = {}
        for gpu, proc in self.procs.items():
            codes[gpu] = procs.terminate(proc, grace_s=grace_s)
            (self.registry / f"{server_name(gpu)}.json").unlink(missing_ok=True)
        (self.run_dir / STATE_FILE).unlink(missing_ok=True)
        for gpu, code in codes.items():
            log(f"[servers] {server_name(gpu)}: stopped (exit {code})")


def stop_recorded(run_dir: Path, grace_s: float = 60.0, log=print) -> int:
    """Stop servers recorded in ``<run>/servers.json`` by an earlier ``serve`` (detached) invocation.

    Signals a recorded process group only if that pid still runs the server script with this run's registry
    and has the recorded start time (protection against pid reuse). Returns the number of groups signalled.
    """
    path = run_dir / STATE_FILE
    if not path.is_file():
        log(f"[servers] no {path}; nothing to stop")
        return 0
    state = json.loads(path.read_text())
    signalled = 0
    for gpu, rec in state.items():
        pid = int(rec["pid"])
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            argv = []
        ours = (
            procs.pid_alive(pid)
            and _proc_start_ticks(pid) == rec.get("start_ticks")
            and any(a.endswith(b"serve_world_model.py") for a in argv)
            and rec["registry"].encode() in argv
            and os.getpgid(pid) == pid
        )
        if not ours:
            log(f"[servers] GPU {gpu}: pid {pid} is gone or not our server; not signalled")
        else:
            os.killpg(pid, signal.SIGTERM)
            signalled += 1
            deadline = time.monotonic() + grace_s
            while procs.pid_alive(pid) and time.monotonic() < deadline:
                time.sleep(1.0)
            if procs.pid_alive(pid) and _proc_start_ticks(pid) == rec.get("start_ticks"):
                os.killpg(pid, signal.SIGKILL)
            log(f"[servers] GPU {gpu}: pid {pid} stopped")
        (Path(rec["registry"]) / f"{rec['name']}.json").unlink(missing_ok=True)
    path.unlink(missing_ok=True)
    return signalled
