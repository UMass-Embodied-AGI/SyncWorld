# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Queue submission, supervised Isaac Sim workers, watchdog, cost guard and completion detection.

Workers are ``scripts/serve_robolab.py`` processes of the policy harness that claim requests from ``<run>/queue``.
Each worker slot has a supervisor thread with this restart policy:
exit 0 -> slot done; 75 -> restart now; 126/127 -> give up; other -> restart after 10 s; give up after 5
consecutive failures.
"""

from __future__ import annotations

import json
import shutil
import signal
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from robolab_eval import procs
from robolab_eval.config import ensure_harness_importable
from robolab_eval.plan import Entry

EXIT_FINISHED, EXIT_RECYCLE = 0, 75
EXIT_GIVE_UP = (126, 127)
MAX_FAILURES = 5
RESTART_DELAY_S = 10.0


def open_queue(path: Path):
    ensure_harness_importable()
    from policy_harness.episode_queue import EpisodeQueue

    return EpisodeQueue(path)


# ------------------------------------------------------------------------------------------------ results
def result_row(output_dir: Path) -> dict[str, Any] | None:
    """Last JSON line of ``<output_dir>/episode_results.jsonl`` or None."""
    path = output_dir / "episode_results.jsonl"
    try:
        lines = [line for line in path.read_text().splitlines() if line.strip()]
    except OSError:
        return None
    for line in reversed(lines):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return None


def queue_index(queue) -> dict[str, tuple[str, dict[str, Any]]]:
    """output_dir -> (state, request) over pending/running/done/failed (+ staging)."""
    index: dict[str, tuple[str, dict[str, Any]]] = {}
    for state in ("done", "failed", "pending", "running"):
        for request in queue.list(state):
            index[str(request.get("output_dir"))] = (state, request)
    for path in sorted((Path(queue.root) / "staging").glob("*.json")):
        try:
            request = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        index.setdefault(str(request.get("output_dir")), ("staging", request))
    return index


def submit_entries(queue, entries: list[Entry], *, retry_failed: bool = False, log=print) -> dict[str, list[str]]:
    """Submit planned keys in plan order; skip finished / queued ones (resumable)."""
    if retry_failed:
        for request_id in queue.retry_failed():
            log(f"[queue] failed request {request_id} returned to pending (one more attempt)")
    index = queue_index(queue)
    out: dict[str, list[str]] = {"submitted": [], "queued": [], "finished": [], "failed": [], "moved": []}
    for entry in entries:
        state = index.get(entry.output_dir, (None, None))[0]
        out_dir = Path(entry.output_dir)
        if state in ("pending", "running", "staging"):
            out["queued"].append(entry.key)
            continue
        if state == "done" or result_row(out_dir) is not None:
            out["finished"].append(entry.key)
            continue
        if state == "failed":
            out["failed"].append(entry.key)
            continue
        if out_dir.exists() and any(out_dir.iterdir()):
            aside = out_dir.with_name(f"{out_dir.name}.prev-{time.strftime('%Y%m%dT%H%M%S')}")
            shutil.move(str(out_dir), str(aside))  # leftovers of an unrecorded attempt: spend counted, outcome not
            out["moved"].append(str(aside))
        queue.submit(list(entry.argv), output_dir=entry.output_dir, label=entry.key,
                     max_minutes=entry.max_minutes, max_attempts=entry.max_attempts)
        out["submitted"].append(entry.key)
    return out


def completion(queue, entries: list[Entry], *, stranded_after_s: float = 300.0) -> dict[str, Any]:
    """Progress of the planned keys; ``complete`` once every key is done/failed (or stranded in staging)."""
    index = queue_index(queue)
    now = time.time()
    counts = {"done": 0, "failed": 0, "pending": 0, "running": 0, "staging": 0, "absent": 0}
    stranded = []
    for entry in entries:
        state, request = index.get(entry.output_dir, (None, None))
        if state is None:
            state = "done" if result_row(Path(entry.output_dir)) is not None else "absent"
        counts[state] += 1
        if state == "staging":
            staged = Path(queue.root) / "staging" / f"{request['id']}.json"
            try:
                age = now - staged.stat().st_mtime
            except OSError:
                age = 0.0
            if age > stranded_after_s:
                stranded.append(entry.key)
    active = counts["pending"] + counts["running"] + counts["absent"] + (counts["staging"] - len(stranded))
    return {"counts": counts, "stranded": stranded, "complete": active == 0}


# ------------------------------------------------------------------------------------------------ supervisor
@dataclass
class WorkerSlot:
    """One supervised worker slot: (re)starts its worker process by the exit-code policy."""

    worker_id: str
    gpu: int
    cmd: list[str]
    env: dict[str, str]
    log_path: Path
    initial_delay_s: float = 0.0
    restart_delay_s: float = RESTART_DELAY_S
    max_failures: int = MAX_FAILURES
    proc: Any = None
    starts: int = 0
    failures: int = 0
    exit_codes: list[int] = field(default_factory=list)
    outcome: str = "pending"  # pending | running | done | gave-up | stopped
    _stop: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    thread: threading.Thread | None = None

    def start(self) -> None:
        self.thread = threading.Thread(target=self._loop, name=self.worker_id, daemon=True)
        self.thread.start()

    def _sleep(self, seconds: float) -> bool:
        """Interruptible sleep; True if the slot was asked to stop."""
        return self._stop.wait(seconds)

    def _loop(self) -> None:
        if self.initial_delay_s > 0 and self._sleep(self.initial_delay_s):
            self.outcome = "stopped"
            return
        while not self._stop.is_set():
            with self._lock:
                if self._stop.is_set():
                    break
                self.proc = procs.spawn(self.cmd, env=self.env, log_path=self.log_path)
                self.starts += 1
                self.outcome = "running"
            code = self.proc.wait()
            self.exit_codes.append(code)
            if code == EXIT_FINISHED:
                self.outcome = "done"
                return
            if self._stop.is_set():
                break
            if code in EXIT_GIVE_UP:
                self.outcome = "gave-up"
                return
            if code == EXIT_RECYCLE:
                self.failures = 0
                continue
            self.failures += 1
            if self.failures >= self.max_failures:
                self.outcome = "gave-up"
                return
            if self._sleep(self.restart_delay_s):
                break
        self.outcome = "stopped"

    def request_stop(self) -> None:
        """No more restarts; the current process is left to exit on its own (STOP file)."""
        self._stop.set()

    def terminate_once(self) -> bool:
        """One SIGTERM to the current worker's process group (it releases its request)."""
        with self._lock:
            proc = self.proc
        return proc is not None and procs.signal_group(proc, signal.SIGTERM)

    def kill(self) -> bool:
        with self._lock:
            proc = self.proc
        return proc is not None and procs.signal_group(proc, signal.SIGKILL)

    def alive(self) -> bool:
        return self.thread is not None and self.thread.is_alive()


def worker_command(isaac_python: str, scripts_dir: Path, queue_dir: Path, worker_id: str, *,
                   max_requests: int = 20) -> list[str]:
    return [isaac_python, "-B", str(scripts_dir / "serve_robolab.py"), "--headless", "--device", "cuda:0", "--queue",
            str(queue_dir), "--worker-id", worker_id, "--claim-order", "oldest", "--max-requests", str(max_requests),
            "--idle-exit-minutes", "0"]


def worker_env(gpu: int, *, omni_config_path: str | None = None, codex_bin: str | None = None,
               claude_bin: str | None = None) -> dict[str, str]:
    extra = {"CUDA_VISIBLE_DEVICES": str(gpu), "OMNI_KIT_ACCEPT_EULA": "YES", "PYTHONNOUSERSITE": "1"}
    optional = {"OMNI_CONFIG_PATH": omni_config_path, "POLICY_HARNESS_CODEX_BIN": codex_bin,
                "POLICY_HARNESS_CLAUDE_BIN": claude_bin}
    extra.update({key: value for key, value in optional.items() if value})  # unset keys stay inherited
    return procs.child_env(extra)


def memory_fit(total_gib: float, *, servers: int, workers: int, server_gib: float = 47.0,
               worker_gib: float = 11.6, headroom_gib: float = 15.0) -> tuple[bool, float]:
    """The reference memory-fit rule for one GPU: servers*47 + workers*11.6 + 15 <= total."""
    need = servers * server_gib + workers * worker_gib + headroom_gib
    return need <= total_gib, need


# ------------------------------------------------------------------------------------------------ run loop
@dataclass
class QueueRunner:
    """Supervise the slots until every planned key is done/failed; watchdog, cost guard, health check."""

    queue: Any
    entries: list[Entry]
    slots: list[WorkerSlot]
    episode_timeout_s: float = 180 * 60.0
    kill_after_s: float = 120.0
    watchdog_every_s: float = 60.0
    cost_every_s: float = 300.0
    poll_s: float = 10.0
    stop_grace_s: float = 900.0
    max_cost_usd: float | None = None
    cost_fn: Any = None  # () -> float spend so far
    servers_alive_fn: Any = None  # () -> dict[gpu, bool]
    status_path: Path | None = None
    log: Any = print
    _signalled: dict[str, dict[str, Any]] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)

    def _note(self, message: str) -> None:
        self.events.append(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {message}")
        self.log(message)

    def watchdog(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        for request_id in self.queue.recover_stale():
            self._note(f"[watchdog] released stale request {request_id}")
        slots = {slot.worker_id: slot for slot in self.slots}
        for request in self.queue.list("running"):
            worker = request.get("worker") or {}
            slot = slots.get(worker.get("worker_id"))
            if slot is None:
                continue
            age = now - float(request.get("started", now))
            rid = request["id"]
            record = self._signalled.get(rid)
            if record is not None and record.get("started") != request.get("started"):
                del self._signalled[rid]  # a new claim (a retry) of a request signalled earlier: watch it afresh
                record = None
            if record is None:
                if age <= self.episode_timeout_s:
                    continue
                proc = slot.proc
                if proc is not None and proc.pid == worker.get("pid") and proc.poll() is None:
                    self.queue.mark_watchdog_stop(request)  # the worker counts the attempt, even while STOP is set
                    procs.signal_group(proc, signal.SIGTERM)  # once per request; the worker releases it
                    self._signalled[rid] = {"time": now, "proc": proc, "killed": False,
                                            "started": request.get("started")}
                    self._note(f"[watchdog] {request.get('label')}: running {age / 60:.1f} min > "
                               f"{self.episode_timeout_s / 60:g}; SIGTERM {slot.worker_id} (pid {proc.pid})")
                else:
                    state = self.queue.release(request, "watchdog: worker process gone")
                    self._note(f"[watchdog] {request.get('label')}: worker process gone; request -> {state}")
                continue
            proc = record["proc"]
            if proc.poll() is None:
                if not record["killed"] and now - record["time"] > self.kill_after_s:
                    procs.signal_group(proc, signal.SIGKILL)
                    record["killed"] = True
                    self._note(f"[watchdog] pid {proc.pid} ignored SIGTERM for {self.kill_after_s:g} s; SIGKILL")
            else:
                state = self.queue.release(
                    request, f"watchdog: request ran longer than {self.episode_timeout_s / 60:g} min; worker killed")
                self._note(f"[watchdog] {request.get('label')}: request -> {state}")

    def _write_status(self, progress: dict[str, Any]) -> None:
        if self.status_path is None:
            return
        data = {
            "updated": time.time(), "progress": progress,
            "slots": [{"worker_id": s.worker_id, "gpu": s.gpu, "outcome": s.outcome, "starts": s.starts,
                       "failures": s.failures, "exit_codes": s.exit_codes[-10:],
                       "pid": s.proc.pid if s.proc is not None else None} for s in self.slots],
            "events": self.events[-50:],
        }
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1) + "\n")
        tmp.replace(self.status_path)

    def run(self, stop: threading.Event | None = None) -> dict[str, Any]:
        stop = stop or threading.Event()
        self.queue.set_stop(False)
        for slot in self.slots:
            slot.start()
        last_watchdog = last_cost = time.monotonic()
        reason = "complete"
        progress: dict[str, Any] = {}
        try:
            while True:
                progress = completion(self.queue, self.entries)
                self._write_status(progress)
                if progress["complete"]:
                    break
                if not any(slot.alive() for slot in self.slots):
                    reason = "no worker left (all slots finished or gave up)"
                    break
                if stop.is_set():
                    reason = "interrupted"
                    break
                if time.monotonic() - last_watchdog >= self.watchdog_every_s:
                    last_watchdog = time.monotonic()
                    self.watchdog()
                    if self.servers_alive_fn is not None:
                        alive = self.servers_alive_fn()
                        if alive and not any(alive.values()):
                            self._note("[servers] every world-model server has exited; writing STOP")
                            reason = "world-model servers exited"
                            break
                        dead = [gpu for gpu, ok in alive.items() if not ok]
                        if dead:
                            self._note(f"[servers] server(s) on GPU {dead} exited; previews go to the others")
                if self.max_cost_usd is not None and time.monotonic() - last_cost >= self.cost_every_s:
                    last_cost = time.monotonic()
                    spent = float(self.cost_fn()) if self.cost_fn else 0.0
                    if spent > self.max_cost_usd:
                        self._note(f"[cost] estimated spend ${spent:.2f} > --max-cost-usd {self.max_cost_usd:g}; STOP "
                                   "(running episodes finish, no new claims)")
                        self.queue.set_stop(True)
                        reason = "cost limit"
                        self.max_cost_usd = None  # report once; keep waiting for running episodes
                stop.wait(self.poll_s)
        except KeyboardInterrupt:
            reason = "interrupted"
        graceful = reason != "interrupted"
        try:
            self.shutdown(graceful=graceful)
        except KeyboardInterrupt:
            if not graceful:
                raise
            reason = "interrupted"  # interrupted while waiting for the workers to finish: stop them now
            self.shutdown(graceful=False)
        progress = completion(self.queue, self.entries)
        self._write_status(progress)
        return {"reason": reason, "progress": progress, "events": self.events,
                "slots": {s.worker_id: {"outcome": s.outcome, "exit_codes": s.exit_codes} for s in self.slots}}

    def shutdown(self, *, graceful: bool) -> None:
        """STOP file; graceful = let workers exit by themselves, else one SIGTERM per worker group."""
        self.queue.set_stop(True)
        for slot in self.slots:
            slot.request_stop()
            if not graceful:
                slot.terminate_once()
        deadline = time.monotonic() + (self.stop_grace_s if graceful else self.kill_after_s)
        while any(slot.alive() for slot in self.slots) and time.monotonic() < deadline:
            time.sleep(1.0)
        for slot in self.slots:
            if slot.alive():
                if graceful:
                    slot.terminate_once()
                    time.sleep(0)
                else:
                    slot.kill()
        end = time.monotonic() + self.kill_after_s
        while any(slot.alive() for slot in self.slots) and time.monotonic() < end:
            time.sleep(1.0)
        for slot in self.slots:
            if slot.alive():
                slot.kill()


def unfinished(queue, entries: list[Entry], *, retry_failed: bool = False) -> list[str]:
    """Keys that still need a worker: not done, no result row, and not failed (unless retrying failed ones)."""
    index = queue_index(queue)
    todo = []
    for entry in entries:
        state = index.get(entry.output_dir, (None, None))[0]
        if state == "done" or (state is None and result_row(Path(entry.output_dir)) is not None):
            continue
        if state == "failed" and not retry_failed:
            continue
        todo.append(entry.key)
    return todo
