#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Episode server worker: start Isaac Sim once, then run harness episode requests from a queue.

Started by a supervisor (one process per worker, several workers per GPU, the GPU chosen with
``CUDA_VISIBLE_DEVICES`` and ``--device cuda:0``). Each request holds the harness options of ``run_robolab.py`` and runs through the same code
(``policy_harness.robolab_bridge.runner.run_harness``), so its outputs match a standalone run. Requests are
queued with ``robolab_queue.py submit``.

Exit codes tell the supervisor what to do next: 0 the worker is finished (idle, ``STOP`` file or
``--deadline``), 75 it served ``--max-requests`` requests and should be restarted in a fresh process, anything
else a request failed and the process is restarted because Isaac Sim may be left in a bad state.
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

COMPONENT_ROOT = Path(__file__).resolve().parent.parent  # holds the policy_harness package
sys.path.insert(0, str(COMPONENT_ROOT))

import cv2  # noqa: E402,F401  -- RoboLab requires cv2 before isaaclab
from isaaclab.app import AppLauncher  # noqa: E402
from policy_harness.episode_queue import (  # noqa: E402
    EpisodeQueue,
    codex_weekly_used_percent,
    recent_output_dirs,
    set_aside_earlier_try,
)
from policy_harness.robolab_bridge.app import close_app  # noqa: E402
from policy_harness.robolab_bridge.options import harness_parser  # noqa: E402

EXIT_FINISHED, EXIT_RECYCLE, EXIT_REQUEST_FAILED = 0, 75, 3
DEADLINE_MARGIN_MINUTES = 3.0  # no request starts this close to --deadline beyond its own --max-minutes
POLL_SECONDS = 10.0  # wait between claims while the queue is empty
HEARTBEAT_SECONDS = 30.0

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--queue", type=Path, required=True, help="Queue directory shared with the clients.")
parser.add_argument("--worker-id", required=True, help="Stable id; a restarted worker releases its old requests.")
parser.add_argument("--deadline", type=float, default=None, help="Unix time after which no request may still run.")
parser.add_argument(
    "--idle-exit-minutes", type=float, default=0.0, help="Exit after this long without requests; 0 never exits."
)
parser.add_argument("--max-requests", type=int, default=20, help="Restart in a fresh process after this many.")
parser.add_argument(
    "--claim-order", choices=["oldest", "random"], default="oldest", help="Which pending request to take next."
)
parser.add_argument(
    "--max-codex-quota-percent",
    type=float,
    default=None,
    help="Claim no new request once the Codex weekly limit, read from recent session logs, reaches this.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from policy_harness.robolab_bridge.runner import run_harness  # noqa: E402


class Heartbeat:
    """Writes the worker's state every few seconds from a background thread."""

    def __init__(self, queue: EpisodeQueue, worker: dict[str, Any], interval: float) -> None:
        self.queue = queue
        self.worker = worker
        self.interval = interval
        self.state = "starting"
        self.current: str | None = None
        self.served = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.beat()
        self._thread.start()

    def beat(self) -> None:
        self.queue.heartbeat(
            self.worker["worker_id"],
            {**self.worker, "state": self.state, "current": self.current, "served": self.served},
        )

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.beat()
            except OSError as error:  # a transient filesystem error must not kill the worker
                print(f"[serve_robolab] heartbeat failed: {error}", flush=True)

    def stop(self) -> None:
        self._stop.set()
        self.state = "exited"
        self.current = None
        self.beat()


def _summarize(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ("env_name", "run", "success", "episode_step", "score", "reason", "harness_imagination", "harness_stats")
    summary = []
    for result in results:
        entry = {key: result.get(key) for key in keys}
        entry["wall_total_s"] = (result.get("timing") or {}).get("wall_total_s")
        summary.append(entry)
    return summary


def serve() -> int:
    queue = EpisodeQueue(args.queue)
    worker = {
        "worker_id": args.worker_id,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device": args.device,
        "code_dir": str(COMPONENT_ROOT),
        "claim_order": args.claim_order,
        "process_started": time.time(),
    }
    heartbeat = Heartbeat(queue, worker, HEARTBEAT_SECONDS)
    heartbeat.start()
    for request_id in queue.recover_worker(args.worker_id):
        print(f"[serve_robolab] released {request_id} left running by this worker's previous process", flush=True)

    current: dict[str, Any] | None = None

    def on_term(signum: int, frame: Any) -> None:
        del frame
        if current is not None:
            # A watchdog stop uses up the attempt; a shutdown of the evaluation (STOP written first) gives it back.
            queue.release_after_signal(current, f"worker terminated by signal {signum}")
        heartbeat.stop()
        sys.stdout.flush()
        os._exit(128 + signum)

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    idle_since = time.monotonic()
    while True:
        if queue.stop_requested():
            print("[serve_robolab] STOP file present; exiting.", flush=True)
            break
        if args.max_codex_quota_percent is not None:
            used = codex_weekly_used_percent(recent_output_dirs(queue))
            if used is not None and used >= args.max_codex_quota_percent:
                print(
                    f"[serve_robolab] Codex weekly limit at {used:g}% (stop at {args.max_codex_quota_percent:g}%); "
                    "exiting.",
                    flush=True,
                )
                break
        for request_id in queue.recover_stale():
            print(f"[serve_robolab] released stale request {request_id}", flush=True)
        minutes_left = None
        if args.deadline is not None:
            minutes_left = (args.deadline - time.time()) / 60.0 - DEADLINE_MARGIN_MINUTES
            if minutes_left <= 0:
                print("[serve_robolab] deadline reached; exiting.", flush=True)
                break
        heartbeat.state = "idle"
        current = queue.claim(worker, max_minutes=minutes_left, order=args.claim_order)
        if current is None:
            if 0 < args.idle_exit_minutes * 60.0 < time.monotonic() - idle_since:
                print(f"[serve_robolab] idle for {args.idle_exit_minutes:g} min; exiting.", flush=True)
                break
            time.sleep(POLL_SECONDS)
            continue

        heartbeat.state, heartbeat.current = "running", current["id"]
        heartbeat.beat()
        print(f"[serve_robolab] request {current['id']} attempt {current['attempts']}: {current['argv']}", flush=True)
        started = time.monotonic()
        try:
            request_args = harness_parser().parse_args(current["argv"])
            moved = set_aside_earlier_try(current, request_args.output_dir.resolve())
            if moved is not None:
                print(f"[serve_robolab] moved the outputs of the earlier tries to {moved}", flush=True)
            results = run_harness(
                request_args,
                device=args.device,
                headless=True,
                provenance={"queue": str(args.queue), "request_id": current["id"], "worker": worker},
            )
        except Exception as error:  # report, release and restart the process
            traceback.print_exc()
            state = queue.release(current, f"{type(error).__name__}: {error}")
            print(f"[serve_robolab] request {current['id']} failed; returned to {state}.", flush=True)
            heartbeat.stop()
            return EXIT_REQUEST_FAILED
        queue.complete(current, _summarize(results))
        print(f"[serve_robolab] request {current['id']} done in {time.monotonic() - started:.0f} s", flush=True)
        current = None
        heartbeat.served += 1
        heartbeat.state, heartbeat.current = "idle", None
        heartbeat.beat()
        idle_since = time.monotonic()
        if heartbeat.served >= args.max_requests:
            print(f"[serve_robolab] served {heartbeat.served} requests; restarting in a fresh process.", flush=True)
            heartbeat.stop()
            return EXIT_RECYCLE
    heartbeat.stop()
    return EXIT_FINISHED


if __name__ == "__main__":
    try:
        code = serve()
    except Exception as error:
        print(f"[serve_robolab] terminated with error: {error}")
        traceback.print_exc()
        code = EXIT_REQUEST_FAILED
    close_app(simulation_app, code)
    sys.exit(code)
