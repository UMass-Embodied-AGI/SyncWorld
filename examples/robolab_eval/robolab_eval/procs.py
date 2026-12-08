# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Child processes: environment building, spawning in a new session, and signalling only our own groups.

Every child is started with ``start_new_session=True``, so its process group id equals its pid. Signals go to
that group only, and only while our ``Popen`` handle reports the child alive (no pid reuse races).
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

TORCHRUN_VARS = (
    "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK", "GROUP_WORLD_SIZE", "MASTER_ADDR",
    "MASTER_PORT", "NODE_RANK",
)
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


def child_env(extra: Mapping[str, str | None] | None = None, *, base: Mapping[str, str] | None = None,
              scrub_torchrun: bool = True) -> dict[str, str]:
    """A copy of ``base`` (default os.environ) with localhost added to NO_PROXY and ``extra`` applied.

    A value of None in ``extra`` removes the variable. os.environ itself is never modified.
    """
    env = dict(os.environ if base is None else base)
    if scrub_torchrun:
        for key in TORCHRUN_VARS:
            env.pop(key, None)
    for key in ("NO_PROXY", "no_proxy"):
        items = [item for item in env.get(key, "").split(",") if item]
        env[key] = ",".join(items + [host for host in LOCAL_HOSTS if host not in items])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key, value in (extra or {}).items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = str(value)
    return env


def spawn(cmd: list[str], *, env: Mapping[str, str], log_path: Path, cwd: str | Path | None = None,
          append: bool = True) -> subprocess.Popen:
    """Start ``cmd`` in its own session with stdout+stderr appended to ``log_path``."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab" if append else "wb") as log:
        log.write(f"\n# {time.strftime('%Y-%m-%dT%H:%M:%S')} start: {' '.join(cmd)}\n".encode())
        log.flush()
        return subprocess.Popen(
            cmd, env=dict(env), cwd=str(cwd) if cwd else None, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )


def signal_group(proc: subprocess.Popen, sig: int) -> bool:
    """Send ``sig`` to the process group of our child ``proc``; False if it already exited."""
    if proc.poll() is not None:
        return False
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        return False
    return True


def wait_exit(proc: subprocess.Popen, timeout_s: float, *, stop_check=None) -> int | None:
    """Wait up to ``timeout_s`` for ``proc``; returns its exit code or None if still running."""
    deadline = time.monotonic() + timeout_s
    while True:
        code = proc.poll()
        if code is not None:
            return code
        if time.monotonic() >= deadline or (stop_check is not None and stop_check()):
            return None
        time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))


def terminate(proc: subprocess.Popen, *, grace_s: float = 60.0) -> int | None:
    """SIGTERM the child's group once, SIGKILL the group after ``grace_s``; returns the exit code."""
    if signal_group(proc, signal.SIGTERM):
        code = wait_exit(proc, grace_s)
        if code is not None:
            return code
        signal_group(proc, signal.SIGKILL)
        return wait_exit(proc, 10.0)
    return proc.poll()


def pid_alive(pid: int) -> bool:
    """Whether a process with ``pid`` exists on this host and is not a zombie (reads /proc; sends nothing)."""
    stat = Path(f"/proc/{int(pid)}/stat")
    try:
        state = stat.read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError, ValueError):
        return False
    return state != "Z"
