# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Supervisor exit-code policy, watchdog, queue submission/resume and the run loop, with fake worker scripts."""

import json
import sys
import time
from pathlib import Path

import pytest

from robolab_eval import procs, workers
from robolab_eval.config import ConfigError, ensure_harness_importable
from robolab_eval.plan import Entry

EXIT_SCRIPT = r'''
import os, sys
counter = os.environ["FAKE_COUNTER"]
codes = [int(c) for c in os.environ["FAKE_CODES"].split(",")]
with open(counter, "a") as handle:
    handle.write("x")
n = len(open(counter).read())
sys.exit(codes[min(n, len(codes)) - 1])
'''

QUEUE_WORKER = r'''
import json, os, signal, socket, sys, time
sys.path.insert(0, os.environ["FAKE_COMPONENT_ROOT"])
from policy_harness.episode_queue import EpisodeQueue
args = sys.argv[1:]
queue = EpisodeQueue(args[args.index("--queue") + 1])
worker = {"worker_id": args[args.index("--worker-id") + 1], "host": socket.gethostname(), "pid": os.getpid()}
mode = os.environ.get("FAKE_MODE", "complete")
current = None
def on_term(signum, frame):  # as scripts/serve_robolab.py
    if current is not None:
        queue.release_after_signal(current, f"worker terminated by signal {signum}")
    os._exit(128 + signum)
signal.signal(signal.SIGTERM, signal.SIG_IGN if mode == "hang_ignore_term" else on_term)
queue.heartbeat(worker["worker_id"], {**worker, "state": "idle"})
while True:
    if queue.stop_requested():
        sys.exit(0)
    current = queue.claim(worker)
    if current is None:
        time.sleep(0.1)
        continue
    if mode.startswith("hang"):
        time.sleep(600)
    out = current["output_dir"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "episode_results.jsonl"), "w") as handle:
        handle.write(json.dumps({"success": True, "episode_step": 5}) + "\n")
    queue.complete(current, [{"success": True}])
    current = None
'''


def _slot(tmp_path, codes, **kwargs):
    script = tmp_path / "exit_worker.py"
    script.write_text(EXIT_SCRIPT)
    counter = tmp_path / "counter.txt"
    env = procs.child_env({"FAKE_COUNTER": str(counter), "FAKE_CODES": ",".join(map(str, codes))})
    slot = workers.WorkerSlot(worker_id="run-g0-w0", gpu=0, cmd=[sys.executable, "-B", str(script)], env=env,
                              log_path=tmp_path / "w.log", restart_delay_s=0.05, **kwargs)
    return slot, counter


def _join(slot, timeout=30.0):
    slot.thread.join(timeout)
    assert not slot.alive()


@pytest.mark.parametrize("codes,outcome,starts", [
    ([75, 3, 75, 0], "done", 4),
    ([127], "gave-up", 1),
    ([126], "gave-up", 1),
    ([1, 1, 1, 1, 1, 1], "gave-up", 5),
    ([1, 1, 1, 1, 75, 1, 1, 1, 1, 0], "done", 10),
])
def test_exit_code_policy(tmp_path, codes, outcome, starts):
    slot, _ = _slot(tmp_path, codes)
    slot.start()
    _join(slot)
    assert slot.outcome == outcome
    assert slot.starts == starts


def test_stop_during_restart_delay(tmp_path):
    slot, _ = _slot(tmp_path, [1, 0])
    slot.restart_delay_s = 30.0
    slot.start()
    deadline = time.monotonic() + 20
    while not slot.exit_codes and time.monotonic() < deadline:
        time.sleep(0.05)
    slot.request_stop()
    _join(slot, 5.0)
    assert slot.outcome == "stopped" and slot.starts == 1


def test_memory_fit_rule():
    assert workers.memory_fit(179.0, servers=1, workers=2) == (True, pytest.approx(85.2))
    assert workers.memory_fit(79.6, servers=1, workers=2)[0] is False
    assert workers.memory_fit(95.0, servers=1, workers=3)[0] is False


# ------------------------------------------------------------------------------------------------ queue
@pytest.fixture
def harness():
    try:
        return ensure_harness_importable()
    except ConfigError as error:
        pytest.skip(f"policy harness unavailable: {error}")


def _entries(tmp_path, n=3):
    return [Entry(key=f"arm_x/GrabABagelTask/ep{i:02d}", arm="a", label="arm_x", kind="none", task="GrabABagelTask",
                  episode=i, steps=450, calibration="null", output_dir=str(tmp_path / "episodes" / f"ep{i:02d}"),
                  argv=("--task", "GrabABagelTask", "--output-dir", str(tmp_path / "episodes" / f"ep{i:02d}")),
                  max_minutes=67.0, max_attempts=2) for i in range(1, n + 1)]


def _queue_slot(tmp_path, harness, queue_dir, mode, worker_id="run-g0-w0", **kwargs):
    script = tmp_path / "queue_worker.py"
    script.write_text(QUEUE_WORKER)
    env = procs.child_env({"FAKE_COMPONENT_ROOT": str(harness.parent), "FAKE_MODE": mode})
    return workers.WorkerSlot(worker_id=worker_id, gpu=0, cmd=[sys.executable, "-B", str(script), "--queue",
                              str(queue_dir), "--worker-id", worker_id], env=env, log_path=tmp_path / f"{worker_id}.log",
                              restart_delay_s=0.05, **kwargs)


def test_submit_resume_and_run_loop(tmp_path, harness):
    queue = workers.open_queue(tmp_path / "queue")
    entries = _entries(tmp_path)
    leftover = Path(entries[0].output_dir)
    leftover.mkdir(parents=True)
    (leftover / "junk.txt").write_text("x")
    first = workers.submit_entries(queue, entries, log=lambda m: None)
    assert len(first["submitted"]) == 3 and len(first["moved"]) == 1
    again = workers.submit_entries(queue, entries, log=lambda m: None)
    assert len(again["queued"]) == 3 and not again["submitted"]
    slots = [_queue_slot(tmp_path, harness, tmp_path / "queue", "complete", worker_id=f"run-g0-w{i}") for i in range(2)]
    runner = workers.QueueRunner(queue=queue, entries=entries, slots=slots, poll_s=0.2, stop_grace_s=20.0,
                                 status_path=tmp_path / "status.json", log=lambda m: None)
    outcome = runner.run()
    assert outcome["reason"] == "complete" and outcome["progress"]["counts"]["done"] == 3
    assert {s.outcome for s in slots} == {"done"}
    assert queue.stop_requested()
    assert json.loads((tmp_path / "status.json").read_text())["progress"]["complete"]
    resumed = workers.submit_entries(queue, entries, log=lambda m: None)
    assert len(resumed["finished"]) == 3 and not resumed["submitted"]


def test_watchdog_sigterm_releases_once(tmp_path, harness):
    queue = workers.open_queue(tmp_path / "queue")
    entries = _entries(tmp_path, 1)
    workers.submit_entries(queue, entries, log=lambda m: None)
    slot = _queue_slot(tmp_path, harness, tmp_path / "queue", "hang", max_failures=1)
    runner = workers.QueueRunner(queue=queue, entries=entries, slots=[slot], episode_timeout_s=0.5, kill_after_s=5.0,
                                 log=lambda m: None)
    slot.start()
    deadline = time.monotonic() + 20
    while not queue.list("running") and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.7)
    runner.watchdog()
    _join(slot, 20.0)
    runner.watchdog()  # the request was released by the worker: nothing left to signal
    pending = queue.list("pending")
    assert len(pending) == 1 and pending[0]["attempts"] == 1
    assert "signal 15" in pending[0]["history"][-1]["error"]
    assert slot.exit_codes == [143] and slot.outcome == "gave-up"
    assert sum("SIGTERM" in e for e in runner.events) == 1


def _wait_running(queue, attempts):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        running = queue.list("running")
        if running and running[0]["attempts"] == attempts:
            return
        time.sleep(0.05)
    pytest.fail(f"no request running its attempt {attempts}")


def test_a_watchdog_stop_counts_while_stop_is_set_and_a_shutdown_gives_the_attempt_back(tmp_path, harness):
    queue = workers.open_queue(tmp_path / "queue")
    entries = _entries(tmp_path, 1)
    workers.submit_entries(queue, entries, log=lambda m: None)
    slot = _queue_slot(tmp_path, harness, tmp_path / "queue", "hang", max_failures=1)
    runner = workers.QueueRunner(queue=queue, entries=entries, slots=[slot], episode_timeout_s=0.5, kill_after_s=5.0,
                                 log=lambda m: None)
    slot.start()
    _wait_running(queue, 1)
    queue.set_stop(True)  # e.g. the cost limit was reached: running episodes may finish, nothing new is claimed
    time.sleep(0.7)
    runner.watchdog()
    _join(slot, 20.0)
    pending = queue.list("pending")
    assert len(pending) == 1 and pending[0]["attempts"] == 1  # the watchdog's stop used up the attempt
    queue.set_stop(False)
    slot = _queue_slot(tmp_path, harness, tmp_path / "queue", "hang", max_failures=1)
    runner = workers.QueueRunner(queue=queue, entries=entries, slots=[slot], kill_after_s=5.0, log=lambda m: None)
    slot.start()
    _wait_running(queue, 2)
    runner.shutdown(graceful=False)  # STOP, then SIGTERM: the evaluation shuts down
    pending = queue.list("pending")
    assert len(pending) == 1 and pending[0]["attempts"] == 1 and len(pending[0]["history"]) == 2


def test_a_given_back_try_is_set_aside_and_its_spend_still_counts(tmp_path, harness):
    """claim -> release(count_attempt=False) -> claim: the first try's outputs move to epNN.attempt1 (the worker's
    rule), and the summary and the cost guard count both tries' spend."""
    from policy_harness.episode_queue import set_aside_earlier_try

    from robolab_eval import plan, summarize
    from robolab_eval.config import load_all

    configs = load_all()
    run_dir = tmp_path / "run"
    entry = plan.build_plan(configs, ["nopreview-gpt-low"], run_dir=run_dir, calibration_root=tmp_path / "clips",
                            tasks=["GrabABagelTask"], episodes=[1])[0]
    queue = workers.open_queue(run_dir / "queue")
    workers.submit_entries(queue, [entry], log=lambda m: None)
    out = Path(entry.output_dir)

    def turn(session, tokens):
        return {"event": "turn", "session_id": session,
                "usage": {"input_tokens": tokens, "cached_input_tokens": 0, "output_tokens": tokens // 10}}

    def play(request, session, tokens, *, finish):
        """One try as the worker runs it: set the earlier tries aside, then write the harness outputs."""
        moved = set_aside_earlier_try(request, out)
        trace = out / entry.task / "harness" / f"{entry.task}_{session}" / "trace.jsonl"
        trace.parent.mkdir(parents=True)
        trace.write_text(json.dumps(turn(session, tokens)) + "\n")
        (out / "harness_args.json").write_text(json.dumps({"backend": "codex", "model": "gpt-6.1-sol"}))
        if finish:
            (out / "episode_results.jsonl").write_text(json.dumps({
                "success": True, "episode_step": 10, "harness_trace_name": f"{entry.task}_{session}"}) + "\n")
        return moved

    first = queue.claim({"worker_id": "run-g0-w0"})
    assert play(first, "aaaa1111", 2_000_000, finish=False) is None
    queue.release(first, "worker terminated by signal 15", count_attempt=False)  # stopped by a shutdown
    second = queue.claim({"worker_id": "run-g0-w0"})
    assert second["attempts"] == 1  # the attempt was given back
    assert play(second, "bbbb2222", 1_000_000, finish=True) == out.with_name("ep01.attempt1")
    queue.complete(second, [{"success": True}])
    one = summarize.trace_cost([turn("x", 1_000_000)], "codex", "gpt-6.1-sol", configs.pricing)
    key = summarize.evaluate_key(entry, configs.pricing)
    assert [a.name for a in key.attempts] == ["attempt1", "final"] and key.status == "success"
    assert key.spend_usd == pytest.approx(3 * one) and one > 0
    assert summarize.spend_so_far(run_dir, configs.pricing) == pytest.approx(3 * one)


def test_watchdog_sigkill_then_release(tmp_path, harness):
    queue = workers.open_queue(tmp_path / "queue")
    entries = _entries(tmp_path, 1)
    workers.submit_entries(queue, entries, log=lambda m: None)
    slot = _queue_slot(tmp_path, harness, tmp_path / "queue", "hang_ignore_term", max_failures=1)
    runner = workers.QueueRunner(queue=queue, entries=entries, slots=[slot], episode_timeout_s=0.3, kill_after_s=0.5,
                                 log=lambda m: None)
    slot.start()
    deadline = time.monotonic() + 20
    while not queue.list("running") and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.5)
    runner.watchdog()
    time.sleep(1.0)
    runner.watchdog()  # SIGKILL after kill_after_s
    _join(slot, 20.0)
    runner.watchdog()  # process gone, request still running -> released by the watchdog
    pending = queue.list("pending")
    assert len(pending) == 1 and "watchdog" in pending[0]["history"][-1]["error"]
    assert slot.exit_codes == [-9]


def test_completion_reports_stranded_staging(tmp_path, harness):
    queue = workers.open_queue(tmp_path / "queue")
    entries = _entries(tmp_path, 2)
    workers.submit_entries(queue, entries, log=lambda m: None)
    request = queue.list("pending")[0]
    (tmp_path / "queue" / "pending" / f"{request['id']}.json").rename(tmp_path / "queue" / "staging" / f"{request['id']}.json")
    state = workers.completion(queue, entries, stranded_after_s=-1.0)
    assert state["counts"]["staging"] == 1 and len(state["stranded"]) == 1 and not state["complete"]


def test_the_retry_of_a_watchdog_stop_is_watched_afresh(tmp_path, harness):
    """One QueueRunner across the retry: the record of the signalled first try must not release the retry."""
    queue = workers.open_queue(tmp_path / "queue")
    entries = _entries(tmp_path, 1)
    workers.submit_entries(queue, entries, log=lambda m: None)
    slot = _queue_slot(tmp_path, harness, tmp_path / "queue", "hang", max_failures=5)
    runner = workers.QueueRunner(queue=queue, entries=entries, slots=[slot], episode_timeout_s=0.5, kill_after_s=5.0,
                                 log=lambda m: None)
    slot.start()
    try:
        _wait_running(queue, 1)
        time.sleep(0.7)
        runner.watchdog()  # try 1 ran too long: SIGTERM; the worker releases it (counted) and is restarted
        _wait_running(queue, 2)
        runner.watchdog()  # the retry has just started: nothing to do
        running = queue.list("running")
        assert len(running) == 1 and running[0]["attempts"] == 2
        time.sleep(0.7)
        runner.watchdog()  # the retry ran too long as well: a second SIGTERM, and the request is used up
        deadline = time.monotonic() + 20
        while not queue.list("failed") and time.monotonic() < deadline:
            time.sleep(0.05)
        failed = queue.list("failed")
        assert len(failed) == 1 and [h["error"] for h in failed[0]["history"]] == ["worker terminated by signal 15"] * 2
        assert sum("SIGTERM" in e for e in runner.events) == 2
    finally:
        slot.request_stop()
        slot.kill()
        _join(slot)
