# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import importlib.util
import os
import sys
import threading
from pathlib import Path

import pytest
from policy_harness.episode_queue import EpisodeQueue, set_aside_earlier_try
from policy_harness.robolab_bridge.options import harness_parser

COMPONENT_ROOT = Path(__file__).resolve().parents[2]
ARGV = ["--task", "MarkerInMugTask", "--imagination", "none", "--output-dir", "/tmp/out"]


def worker(worker_id="job-w0"):
    return {"worker_id": worker_id, "host": "a0000"}


def load_client():
    spec = importlib.util.spec_from_file_location("robolab_queue", COMPONENT_ROOT / "scripts" / "robolab_queue.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_claim_complete_moves_request_through_states(tmp_path):
    queue = EpisodeQueue(tmp_path)
    request_id = queue.submit(ARGV, output_dir="/tmp/out", label="marker/none")
    assert queue.counts() == {"pending": 1, "running": 0, "done": 0, "failed": 0}

    request = queue.claim(worker())
    assert request["id"] == request_id
    assert request["attempts"] == 1
    assert request["worker"]["worker_id"] == "job-w0"
    assert queue.counts()["running"] == 1
    assert queue.claim(worker("job-w1")) is None

    queue.complete(request, [{"success": True, "episode_step": 120}])
    assert queue.counts() == {"pending": 0, "running": 0, "done": 1, "failed": 0}
    done = queue.list("done")[0]
    assert done["results"] == [{"success": True, "episode_step": 120}]
    assert done["history"][0]["error"] is None


def test_claim_is_oldest_first_and_respects_time_left(tmp_path):
    queue = EpisodeQueue(tmp_path)
    first = queue.submit(ARGV, output_dir="/a", max_minutes=40)
    second = queue.submit(ARGV, output_dir="/b", max_minutes=10)
    assert queue.claim(worker(), max_minutes=20)["id"] == second
    assert queue.claim(worker(), max_minutes=20) is None
    assert queue.claim(worker(), max_minutes=60)["id"] == first


def test_random_claim_order_takes_every_request_once(tmp_path):
    queue = EpisodeQueue(tmp_path)
    submitted = [queue.submit(ARGV, output_dir=f"/out{i}") for i in range(30)]
    claimed = []
    while (request := queue.claim(worker(), order="random")) is not None:
        claimed.append(request["id"])
    assert sorted(claimed) == sorted(submitted)
    assert claimed != submitted  # 1 in 30! chance of a false failure
    with pytest.raises(ValueError):
        queue.claim(worker(), order="newest")


def test_concurrent_claims_never_share_a_request(tmp_path):
    queue = EpisodeQueue(tmp_path)
    submitted = {queue.submit(ARGV, output_dir=f"/out{i}") for i in range(40)}
    claimed: list[str] = []
    lock = threading.Lock()

    def drain(worker_id):
        own = EpisodeQueue(tmp_path)
        while (request := own.claim(worker(worker_id))) is not None:
            with lock:
                claimed.append(request["id"])

    threads = [threading.Thread(target=drain, args=(f"w{i}",)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(claimed) == sorted(submitted)


def test_release_retries_then_fails(tmp_path):
    queue = EpisodeQueue(tmp_path)
    queue.submit(ARGV, output_dir="/out", max_attempts=2)
    assert queue.release(queue.claim(worker()), "boom") == "pending"
    request = queue.claim(worker())
    assert request["attempts"] == 2
    assert queue.release(request, "boom again") == "failed"
    failed = queue.list("failed")[0]
    assert [entry["error"] for entry in failed["history"]] == ["boom", "boom again"]
    assert "worker" not in failed

    assert queue.retry_failed() == [failed["id"]]
    assert queue.claim(worker())["attempts"] == 3


def test_release_without_counting_gives_the_attempt_back(tmp_path):
    queue = EpisodeQueue(tmp_path)
    queue.submit(ARGV, output_dir="/out", max_attempts=1)
    assert queue.release(queue.claim(worker()), "shut down", count_attempt=False) == "pending"
    request = queue.claim(worker())
    assert request["attempts"] == 1
    assert queue.release(request, "boom") == "failed"


def test_recover_worker_releases_its_running_requests_only(tmp_path):
    queue = EpisodeQueue(tmp_path)
    queue.submit(ARGV, output_dir="/a")
    queue.submit(ARGV, output_dir="/b")
    mine = queue.claim(worker("job-w0"))
    queue.claim(worker("job-w1"))
    assert queue.recover_worker("job-w0") == [mine["id"]]
    assert queue.counts()["pending"] == 1
    assert queue.list("running")[0]["worker"]["worker_id"] == "job-w1"


def test_recover_stale_uses_heartbeats(tmp_path):
    queue = EpisodeQueue(tmp_path, stale_seconds=60)
    queue.submit(ARGV, output_dir="/a")
    queue.submit(ARGV, output_dir="/b")
    queue.submit(ARGV, output_dir="/c")
    alive, silent, exited = (queue.claim(worker(name)) for name in ("alive", "silent", "exited"))
    queue.heartbeat("alive", {"state": "running"})
    queue.heartbeat("silent", {"state": "running"})
    queue.heartbeat("exited", {"state": "exited"})
    now = alive["started"] + 30
    assert queue.recover_stale(now=now) == [exited["id"]]
    assert sorted(queue.recover_stale(now=now + 3600)) == sorted([alive["id"], silent["id"]])


def test_a_watchdog_stop_counts_even_while_stop_is_set(tmp_path):
    queue = EpisodeQueue(tmp_path)
    queue.submit(ARGV, output_dir="/out", max_attempts=3)
    request = queue.claim(worker())
    assert queue.release_after_signal(request, "signal 15") == "pending"  # no STOP: a stray signal counts
    request = queue.claim(worker())
    assert request["attempts"] == 2
    queue.set_stop(True)  # e.g. the cost limit was reached; running episodes may still finish
    queue.mark_watchdog_stop(request)
    assert queue.release_after_signal(request, "signal 15") == "pending"
    request = queue.claim(worker())
    assert request["attempts"] == 3
    # the run's own shutdown (STOP, then the signal) gives the attempt back, although this worker's last watchdog
    # mark names the same request (an earlier try of it)
    assert queue.release_after_signal(request, "signal 15") == "pending"
    assert queue.list("pending")[0]["attempts"] == 2


def test_a_retry_moves_the_earlier_tries_aside_under_new_names(tmp_path):
    queue = EpisodeQueue(tmp_path / "q")
    out = tmp_path / "ep01"
    queue.submit(ARGV, output_dir=str(out), max_attempts=2)
    first = queue.claim(worker())
    assert set_aside_earlier_try(first, out) is None  # the first try starts in place
    out.mkdir()
    (out / "try1.txt").write_text("1")
    queue.release(first, "worker terminated by signal 15", count_attempt=False)  # a shutdown gives the attempt back
    second = queue.claim(worker())
    assert second["attempts"] == 1
    assert set_aside_earlier_try(second, out) == tmp_path / "ep01.attempt1"
    assert (tmp_path / "ep01.attempt1" / "try1.txt").is_file() and not out.exists()
    out.mkdir()
    (out / "try2.txt").write_text("2")
    queue.release(second, "boom")
    third = queue.claim(worker())
    assert set_aside_earlier_try(third, out) == tmp_path / "ep01.attempt2"
    assert (tmp_path / "ep01.attempt2" / "try2.txt").is_file() and (tmp_path / "ep01.attempt1" / "try1.txt").is_file()
    assert set_aside_earlier_try(third, out) is None  # nothing left to move

    # names left by an earlier request for the same directory are never reused
    out = tmp_path / "ep02"
    for name in ("ep02.attempt1", "ep02.attempt3"):
        (tmp_path / name).mkdir()
    queue.submit(ARGV, output_dir=str(out))
    request = queue.claim(worker())
    out.mkdir()
    (out / "try1.txt").write_text("1")
    queue.release(request, "boom")
    assert set_aside_earlier_try(queue.claim(worker()), out) == tmp_path / "ep02.attempt4"
    assert [list((tmp_path / name).iterdir()) for name in ("ep02.attempt1", "ep02.attempt3")] == [[], []]  # untouched


def test_queue_commands_refuse_a_directory_that_is_not_a_queue(tmp_path, monkeypatch):
    client = load_client()
    for command in ("status", "wait", "stop", "cancel", "retry"):
        monkeypatch.setattr(sys, "argv", ["robolab_queue.py", command, "--queue", str(tmp_path / "round1" / "queue")])
        with pytest.raises(SystemExit, match="is not a queue directory"):
            client.main()
    assert not (tmp_path / "round1").exists()  # nothing was created
    EpisodeQueue(tmp_path / "q")
    monkeypatch.setattr(sys, "argv", ["robolab_queue.py", "stop", "--queue", str(tmp_path / "q")])
    assert client.main() == 0 and EpisodeQueue(tmp_path / "q").stop_requested()


def test_stop_file_and_cancel(tmp_path):
    queue = EpisodeQueue(tmp_path)
    ids = [queue.submit(ARGV, output_dir=f"/o{i}") for i in range(3)]
    assert not queue.stop_requested()
    queue.set_stop(True)
    assert queue.stop_requested()
    queue.set_stop(False)
    assert not queue.stop_requested()
    assert queue.cancel_pending([ids[1]]) == [ids[1]]
    assert queue.cancel_pending() == [ids[0], ids[2]]


def test_harness_parser_has_no_isaac_options():
    args = harness_parser().parse_args(ARGV)
    assert args.task == ["MarkerInMugTask"] and args.imagination == "none"
    assert args.max_imaginations_per_decision == 3
    with pytest.raises(SystemExit):
        harness_parser().parse_args([*ARGV, "--headless"])


def test_submit_episodes_writes_one_request_per_episode(tmp_path, monkeypatch, capsys):
    client = load_client()
    root = tmp_path / "run" / "MarkerInMugTask"
    argv = ["--task", "MarkerInMugTask", "--imagination", "none", "--num-runs", "3", "--output-dir", str(root)]
    monkeypatch.setattr(
        sys, "argv", ["robolab_queue.py", "submit", "--queue", str(tmp_path / "q"), "--episodes", "3", "--", *argv]
    )
    assert client.main() == 0
    requests = EpisodeQueue(tmp_path / "q").list("pending")
    assert [r["output_dir"] for r in requests] == [str(root / f"ep{i:02d}") for i in (1, 2, 3)]
    for request in requests:
        parsed = harness_parser().parse_args(request["argv"])
        assert parsed.num_runs == 1
        assert str(parsed.output_dir) == request["output_dir"]
        assert request["label"] == "MarkerInMugTask/none"

    monkeypatch.setattr(
        sys, "argv", ["robolab_queue.py", "submit", "--queue", str(tmp_path / "q"), "--episodes", "1", "--", *argv]
    )
    with pytest.raises(SystemExit, match="already queued"):
        client.main()
    capsys.readouterr()


def test_argv_with_replaces_both_spellings():
    client = load_client()
    assert client._argv_with(["--a", "1", "--b=2", "--c", "3"], "--b", "9") == ["--a", "1", "--c", "3", "--b", "9"]
    assert client._argv_with(["--b", "2", "--c"], "--b", "9") == ["--c", "--b", "9"]
    assert os.path.basename(client.__file__) == "robolab_queue.py"


def test_codex_weekly_used_percent_reads_the_newest_session_log(tmp_path):
    from policy_harness.episode_queue import codex_weekly_used_percent, recent_output_dirs

    def session(output_dir, text, mtime):
        path = output_dir / "codex_home" / "sessions" / "2026" / "10" / "02" / "rollout.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        os.utime(path, (mtime, mtime))

    old, new = tmp_path / "old", tmp_path / "new"
    line = '{{"rate_limits":{{"primary":{{"used_percent":{},"window_minutes":10080}}}}}}\n'
    session(old, line.format(40.0) + line.format(41.0), 1_000)
    session(new, line.format(57.0), 2_000)
    assert codex_weekly_used_percent([str(old), str(new)]) == 57.0
    assert codex_weekly_used_percent([str(old)]) == 41.0
    assert codex_weekly_used_percent([str(tmp_path / "missing")]) is None

    queue = EpisodeQueue(tmp_path / "q")
    queue.submit(ARGV, output_dir=str(old))
    queue.complete(queue.claim(worker()), [])
    queue.submit(ARGV, output_dir=str(new))
    queue.claim(worker())
    assert sorted(recent_output_dirs(queue)) == sorted([str(old), str(new)])
