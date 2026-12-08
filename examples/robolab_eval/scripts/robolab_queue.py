#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Client of the RoboLab episode server: queue harness episodes and watch progress.

Runs with any Python 3.10+ (standard library only). Typical use, with episode servers (``serve_robolab.py``)
started on the GPUs separately:

    Q=<queue directory>
    python scripts/robolab_queue.py submit --queue $Q --episodes 10 --max-minutes 90 -- \
        --task MarkerInMugTask --imagination none --gripper-fix uninstance --astra-gripper-state \
        --output-dir <run_dir>/MarkerInMugTask
    python scripts/robolab_queue.py status --queue $Q
    python scripts/robolab_queue.py wait --queue $Q

The options after ``--`` are those of ``run_robolab.py`` without Isaac Sim's launcher options; servers run
headless on their own GPU. With ``--episodes N`` the output directory becomes a root with one ``epNN``
directory per single-episode request.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

COMPONENT_ROOT = Path(__file__).resolve().parent.parent  # holds the policy_harness package
sys.path.insert(0, str(COMPONENT_ROOT))

from policy_harness.episode_queue import STATES, EpisodeQueue  # noqa: E402
from policy_harness.robolab_bridge.options import check_harness_args, harness_parser  # noqa: E402


def _argv_with(argv: list[str], option: str, value: str) -> list[str]:
    """Replace or append ``option value`` in an argument list."""
    result, skip = [], False
    for index, token in enumerate(argv):
        if skip:
            skip = False
            continue
        if token == option:
            skip = index + 1 < len(argv)
            continue
        if token.startswith(option + "="):
            continue
        result.append(token)
    return [*result, option, value]


def cmd_submit(args: argparse.Namespace) -> int:
    queue = EpisodeQueue(args.queue)
    argv = list(args.harness_args)
    if argv and argv[0] == "--":
        argv = argv[1:]
    parsed = harness_parser().parse_args(argv)  # exits with the usual message on a bad option
    check_harness_args(parsed)
    root = parsed.output_dir.resolve()
    if args.episodes:
        jobs = [
            (
                _argv_with(_argv_with(argv, "--output-dir", str(root / f"ep{index:02d}")), "--num-runs", "1"),
                root / f"ep{index:02d}",
            )
            for index in range(args.first_episode, args.first_episode + args.episodes)
        ]
    else:
        jobs = [(_argv_with(argv, "--output-dir", str(root)), root)]

    queued = {request["output_dir"] for state in ("pending", "running") for request in queue.list(state)}
    for _, output_dir in jobs:
        if str(output_dir) in queued:
            sys.exit(f"{output_dir} is already queued or running")
        if not args.allow_existing and output_dir.exists() and any(output_dir.iterdir()):
            sys.exit(f"{output_dir} exists and is not empty (pass --allow-existing to resume into it)")

    label = args.label or f"{','.join(parsed.task)}/{parsed.imagination}"
    for request_argv, output_dir in jobs:
        request_id = queue.submit(
            request_argv,
            output_dir=str(output_dir),
            label=label,
            max_minutes=args.max_minutes,
            max_attempts=args.max_attempts,
        )
        print(f"{request_id}  {label}  {output_dir}")
    return 0


def _age(seconds: float) -> str:
    seconds = max(0.0, seconds)
    return f"{seconds / 60:.1f}m" if seconds < 3600 else f"{seconds / 3600:.1f}h"


def cmd_status(args: argparse.Namespace) -> int:
    queue = EpisodeQueue(args.queue)
    for request_id in queue.recover_stale():
        print(f"released stale request {request_id}")
    now = time.time()
    counts = queue.counts()
    print(
        "  ".join(f"{state} {count}" for state, count in counts.items())
        + ("  [STOP set]" if queue.stop_requested() else "")
    )

    live = [beat for beat in queue.workers() if beat.get("state") != "exited" and now - beat["updated"] < 3600]
    if live:
        print("\nworkers:")
        for beat in live:
            print(
                f"  {beat['worker_id']:<16} {beat.get('state', '?'):<8} served {beat.get('served', 0):<3} "
                f"{beat.get('host', '?')} gpu {beat.get('gpu')}  heartbeat {_age(now - beat['updated'])} ago"
                + (f"  -> {beat['current']}" if beat.get("current") else "")
            )

    running = queue.list("running")
    if running:
        print("\nrunning:")
        for request in running:
            print(
                f"  {request['id']}  {request['label']:<40} {_age(now - request.get('started', now)):>6}  "
                f"attempt {request['attempts']}  {request['worker'].get('worker_id')}"
            )

    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for request in queue.list("done"):
        for result in request.get("results") or []:
            group = groups[request["label"]]
            group[0] += bool(result.get("success"))
            group[1] += 1
            group[2] += int(result.get("episode_step") or 0)
    failed = defaultdict(int)
    for request in queue.list("failed"):
        failed[request["label"]] += 1
    pending = defaultdict(int)
    for request in queue.list("pending"):
        pending[request["label"]] += 1
    labels = sorted(set(groups) | set(pending) | set(failed))
    if labels:
        print("\nby label:              success   mean steps   pending  failed")
        for label in labels:
            success, total, steps = groups[label]
            mean = f"{steps / total:.0f}" if total else "-"
            print(f"  {label:<40} {success:>3}/{total:<4} {mean:>8}   {pending[label]:>6}  {failed[label]:>6}")
    if args.verbose:
        for request in queue.list("failed"):
            last = (request.get("history") or [{}])[-1]
            print(f"\nfailed {request['id']} {request['label']}: {last.get('error')}")
    return 0


def cmd_wait(args: argparse.Namespace) -> int:
    queue = EpisodeQueue(args.queue)
    while True:
        queue.recover_stale()
        counts = queue.counts()
        if counts["pending"] + counts["running"] == 0:
            print(f"{time.strftime('%H:%M:%S')}  done {counts['done']}  failed {counts['failed']}")
            return 0 if counts["failed"] == 0 else 1
        print(f"{time.strftime('%H:%M:%S')}  " + "  ".join(f"{k} {v}" for k, v in counts.items()), flush=True)
        time.sleep(args.poll_seconds)


def cmd_stop(args: argparse.Namespace) -> int:
    EpisodeQueue(args.queue).set_stop(not args.clear)
    print("STOP cleared" if args.clear else "STOP set: workers exit after their current request")
    return 0


def cmd_cancel(args: argparse.Namespace) -> int:
    cancelled = EpisodeQueue(args.queue).cancel_pending(args.ids or None)
    print(f"cancelled {len(cancelled)} pending requests")
    return 0


def cmd_retry(args: argparse.Namespace) -> int:
    retried = EpisodeQueue(args.queue).retry_failed()
    print(f"returned {len(retried)} failed requests to pending")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler, help_text: str) -> argparse.ArgumentParser:
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--queue", type=Path, required=True, help="Queue directory.")
        command.set_defaults(handler=handler)
        return command

    submit = add("submit", cmd_submit, "Queue harness episodes.")
    submit.add_argument("--episodes", type=int, default=0, help="One request per episode under <output-dir>/epNN.")
    submit.add_argument("--first-episode", type=int, default=1)
    submit.add_argument("--label", default="", help="Group name in status; defaults to <task>/<imagination>.")
    submit.add_argument(
        "--max-minutes",
        type=float,
        default=30.0,
        help="A worker started with --deadline claims it only with this much time left.",
    )
    submit.add_argument("--max-attempts", type=int, default=2)
    submit.add_argument("--allow-existing", action="store_true")
    submit.add_argument("harness_args", nargs=argparse.REMAINDER, help="-- followed by run_robolab.py options.")

    status = add("status", cmd_status, "Show requests, workers and success per label.")
    status.add_argument("-v", "--verbose", action="store_true", help="Also print the errors of failed requests.")

    wait = add("wait", cmd_wait, "Block until no request is pending or running.")
    wait.add_argument("--poll-seconds", type=float, default=60.0)

    stop = add("stop", cmd_stop, "Make workers exit after their current request (--clear to undo).")
    stop.add_argument("--clear", action="store_true")

    cancel = add("cancel", cmd_cancel, "Remove pending requests (all, or the given ids).")
    cancel.add_argument("ids", nargs="*")

    add("retry", cmd_retry, "Return failed requests to pending.")

    args = parser.parse_args()
    if args.command != "submit" and not all((args.queue / state).is_dir() for state in STATES):
        # e.g. a run name instead of the run's path: never create a new, empty queue in its place
        sys.exit(f"{args.queue} is not a queue directory (it has no {', '.join(STATES)} directories); the queue of "
                 "a run_eval.py run is <runs_root>/<run>/queue")
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
