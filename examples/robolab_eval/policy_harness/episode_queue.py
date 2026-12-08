# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""A file-based queue of harness episode requests, shared by clients and GPU episode servers.

The queue is a directory on a filesystem that every client and worker mounts. Each request
is one JSON file that moves between state directories by atomic ``rename``:

    pending/  -> running/  -> done/ or failed/

A worker claims a request by renaming it from ``pending/`` to ``running/``; only one rename can succeed.
Workers write a heartbeat to ``workers/<worker id>.json``. A running request whose worker stopped
heartbeating, or whose worker restarted under the same id, returns to ``pending/`` until it has used
``max_attempts`` attempts, and then goes to ``failed/``. A ``STOP`` file makes workers exit after their
current request. A worker stopped by a signal while ``STOP`` is set (the evaluation shuts down) gives its
attempt back, unless the watchdog stopped it (``workers/<worker id>.watchdog``). Before a retry the worker
moves the outputs of the earlier tries aside (``set_aside_earlier_try``). Only the standard library is used,
so clients run with any Python.
"""

from __future__ import annotations

import json
import os
import random
import re
import secrets
import socket
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

STATES = ("pending", "running", "done", "failed")
_WEEKLY_USED = re.compile(r'"used_percent":\s*([0-9.]+),\s*"window_minutes":\s*10080')
_STAGING = "staging"
DEFAULT_STALE_SECONDS = 600.0


def _write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(3)}.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


class EpisodeQueue:
    def __init__(self, root: str | Path, *, stale_seconds: float = DEFAULT_STALE_SECONDS) -> None:
        self.root = Path(root)
        self.stale_seconds = stale_seconds
        for name in (*STATES, _STAGING, "workers", "logs"):
            (self.root / name).mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------------------------------------------- paths
    def _path(self, state: str, request_id: str) -> Path:
        return self.root / state / f"{request_id}.json"

    def list(self, state: str) -> list[dict[str, Any]]:
        requests = (_read_json(path) for path in sorted((self.root / state).glob("*.json")))
        return [request for request in requests if request is not None]

    def counts(self) -> dict[str, int]:
        return {state: len(list((self.root / state).glob("*.json"))) for state in STATES}

    # ---------------------------------------------------------------------------------------------- submission
    def submit(
        self,
        argv: list[str],
        *,
        output_dir: str,
        label: str = "",
        max_minutes: float = 30.0,
        max_attempts: int = 2,
    ) -> str:
        """Queue one request; ``argv`` holds the harness options of ``run_robolab.py`` without Isaac options."""
        request_id = f"{time.strftime('%Y%m%dT%H%M%S')}-{time.time_ns() % 10**9:09d}-{secrets.token_hex(2)}"
        _write_json(
            self._path("pending", request_id),
            {
                "id": request_id,
                "label": label,
                "argv": list(argv),
                "output_dir": output_dir,
                "max_minutes": max_minutes,
                "attempts": 0,
                "max_attempts": max_attempts,
                "submitted": time.time(),
                "submitted_from": socket.gethostname(),
                "history": [],
            },
        )
        return request_id

    def cancel_pending(self, request_ids: list[str] | None = None) -> list[str]:
        """Delete pending requests (all of them when ``request_ids`` is None); running ones are not touched."""
        cancelled = []
        for path in sorted((self.root / "pending").glob("*.json")):
            if request_ids is None or path.stem in request_ids:
                try:
                    path.unlink()
                    cancelled.append(path.stem)
                except FileNotFoundError:
                    pass
        return cancelled

    def retry_failed(self) -> list[str]:
        """Return failed requests to pending with a fresh attempt allowance."""
        retried = []
        for request in self.list("failed"):
            staged = self._stage("failed", request["id"])
            if staged is None:
                continue
            staged["max_attempts"] = staged["attempts"] + 1
            self._unstage(staged, "pending")
            retried.append(request["id"])
        return retried

    # ------------------------------------------------------------------------------------------------- workers
    def claim(
        self, worker: dict[str, Any], *, max_minutes: float | None = None, order: str = "oldest"
    ) -> dict[str, Any] | None:
        """Claim a pending request that fits in ``max_minutes``, the oldest or a random one; None if there is none."""
        if order not in ("oldest", "random"):
            raise ValueError(f"unknown claim order {order!r}")
        paths = sorted((self.root / "pending").glob("*.json"))
        if order == "random":
            random.shuffle(paths)
        for path in paths:
            request = _read_json(path)
            if request is None:
                continue
            if max_minutes is not None and request.get("max_minutes", 0.0) > max_minutes:
                continue
            target = self._path("running", request["id"])
            try:
                os.rename(path, target)
            except FileNotFoundError:
                continue  # another worker claimed it first
            request = _read_json(target) or request
            request["attempts"] = request.get("attempts", 0) + 1
            request["started"] = time.time()
            request["worker"] = {**worker, "claimed": request["started"]}
            _write_json(target, request)
            return request
        return None

    def complete(self, request: dict[str, Any], results: list[dict[str, Any]]) -> None:
        request = dict(request)
        request["finished"] = time.time()
        request["results"] = results
        self._record_attempt(request, error=None)
        _write_json(self._path("done", request["id"]), request)
        self._path("running", request["id"]).unlink(missing_ok=True)

    def release(self, request: dict[str, Any], error: str, *, count_attempt: bool = True) -> str:
        """Return a request whose attempt failed to pending, or to failed once its attempts are used up.

        ``count_attempt=False`` gives the attempt back (the episode was stopped because the evaluation shut down)."""
        staged = self._stage("running", request["id"])
        if staged is None:
            return "missing"
        self._record_attempt(staged, error=error)
        if not count_attempt:
            staged["attempts"] = max(0, staged["attempts"] - 1)
        state = "pending" if staged["attempts"] < staged.get("max_attempts", 1) else "failed"
        self._unstage(staged, state)
        return state

    def mark_watchdog_stop(self, request: dict[str, Any]) -> None:
        """Record that the watchdog is about to stop the worker running ``request`` (call before signalling it)."""
        _write_json(self._watchdog_mark(request), {"id": request["id"], "started": request.get("started")})

    def release_after_signal(self, request: dict[str, Any], error: str) -> str:
        """Release ``request`` whose worker was stopped by a signal. A stop by the watchdog (``mark_watchdog_stop``)
        counts as an attempt, also while ``STOP`` is set; any other stop while ``STOP`` is set (the evaluation is
        shutting down) gives the attempt back."""
        mark = _read_json(self._watchdog_mark(request)) or {}
        by_watchdog = mark.get("id") == request["id"] and mark.get("started") == request.get("started")
        return self.release(request, error, count_attempt=by_watchdog or not self.stop_requested())

    def heartbeat(self, worker_id: str, info: dict[str, Any]) -> None:
        _write_json(
            self.root / "workers" / f"{worker_id}.json", {**info, "worker_id": worker_id, "updated": time.time()}
        )

    def workers(self) -> list[dict[str, Any]]:
        beats = (_read_json(path) for path in sorted((self.root / "workers").glob("*.json")))
        return [beat for beat in beats if beat is not None]

    def recover_worker(self, worker_id: str) -> list[str]:
        """Release the running requests of ``worker_id``, e.g. when it restarts after a crash."""
        return [
            request["id"]
            for request in self._running_by(lambda w: w.get("worker_id") == worker_id)
            if self.release(request, f"worker {worker_id} restarted during the attempt") != "missing"
        ]

    def recover_stale(self, now: float | None = None) -> list[str]:
        """Release running requests whose worker exited or stopped heartbeating."""
        now = time.time() if now is None else now
        beats = {beat["worker_id"]: beat for beat in self.workers()}

        def stale(worker: dict[str, Any]) -> bool:
            beat = beats.get(worker.get("worker_id"))
            if beat is None:
                return now - worker.get("claimed", now) > self.stale_seconds
            return beat.get("state") == "exited" or now - beat.get("updated", 0.0) > self.stale_seconds

        return [
            request["id"]
            for request in self._running_by(stale)
            if self.release(request, f"worker {request['worker'].get('worker_id')} stopped heartbeating") != "missing"
        ]

    def stop_requested(self) -> bool:
        return (self.root / "STOP").exists()

    def set_stop(self, stop: bool) -> None:
        path = self.root / "STOP"
        if stop:
            path.write_text(time.strftime("%Y-%m-%dT%H:%M:%S\n"))
        else:
            path.unlink(missing_ok=True)

    # ------------------------------------------------------------------------------------------------ internal
    def _watchdog_mark(self, request: dict[str, Any]) -> Path:
        return self.root / "workers" / f"{(request.get('worker') or {}).get('worker_id')}.watchdog"

    def _running_by(self, predicate: Any) -> Iterator[dict[str, Any]]:
        for request in self.list("running"):
            if predicate(request.get("worker") or {}):
                yield request

    def _stage(self, state: str, request_id: str) -> dict[str, Any] | None:
        """Move a request out of ``state`` for exclusive editing; None if another process got it first."""
        staged = self.root / _STAGING / f"{request_id}.json"
        try:
            os.rename(self._path(state, request_id), staged)
        except FileNotFoundError:
            return None
        return _read_json(staged)

    def _unstage(self, request: dict[str, Any], state: str) -> None:
        request.pop("worker", None)
        request.pop("started", None)
        _write_json(self._path(state, request["id"]), request)
        (self.root / _STAGING / f"{request['id']}.json").unlink(missing_ok=True)

    @staticmethod
    def _record_attempt(request: dict[str, Any], error: str | None) -> None:
        request.setdefault("history", []).append(
            {
                "attempt": request.get("attempts"),
                "worker": request.get("worker"),
                "started": request.get("started"),
                "ended": time.time(),
                "error": error,
            }
        )


def set_aside_earlier_try(request: dict[str, Any], output_dir: Path) -> Path | None:
    """Before a retry of ``request``, move what its earlier tries left in ``output_dir`` to ``<output_dir>.attempt<k>``.

    ``k`` is the number of earlier tries (``history``: counted attempts and given-back ones alike), raised past any
    ``.attempt<k>`` that already exists (left by an earlier request for the same directory), so a name is never reused.
    Returns the new directory, or None when there was nothing to move."""
    tries = len(request.get("history") or [])
    if not tries or not output_dir.is_dir() or not any(output_dir.iterdir()):
        return None
    pattern = re.compile(re.escape(output_dir.name) + r"\.attempt(\d+)")
    taken = [int(match.group(1)) for path in output_dir.parent.iterdir() if (match := pattern.fullmatch(path.name))]
    target = output_dir.with_name(f"{output_dir.name}.attempt{max([tries, *(k + 1 for k in taken)])}")
    os.rename(output_dir, target)
    return target


def codex_weekly_used_percent(output_dirs: list[str], *, tail_bytes: int = 262144) -> float | None:
    """The Codex weekly limit's ``used_percent`` in the newest session log under ``<dir>/codex_home``."""
    logs = [path for directory in output_dirs for path in Path(directory).glob("codex_home/sessions/*/*/*/*.jsonl")]
    for path in sorted(logs, key=lambda log: log.stat().st_mtime, reverse=True)[:5]:
        with path.open("rb") as handle:
            handle.seek(max(0, path.stat().st_size - tail_bytes))
            found = _WEEKLY_USED.findall(handle.read().decode("utf-8", errors="ignore"))
        if found:
            return float(found[-1])
    return None


def recent_output_dirs(queue: EpisodeQueue, count: int = 20) -> list[str]:
    """Output directories of the running requests and of the most recently finished ones."""
    done = sorted(queue.list("done"), key=lambda request: request.get("finished", 0.0))[-count:]
    return [request["output_dir"] for request in [*queue.list("running"), *done]]
