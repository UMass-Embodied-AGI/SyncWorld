# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Clip validation on synthetic clips; lock / staging / atomic install with a fake recorder script."""

import json
import pickle
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from robolab_eval import calibration

np = pytest.importorskip("numpy")
FRAMES = 9


def write_video(path: Path, frames: int) -> None:
    import imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.random.default_rng(0).integers(0, 255, (frames, 24, 32, 3), dtype=np.uint8)
    try:
        import av  # noqa: F401
        import imageio.v3 as iio

        iio.imwrite(path, data, plugin="pyav", codec="libx264", fps=15)
    except ImportError:
        imageio.mimwrite(path, list(data), fps=15, macro_block_size=8)


def make_clip(clip: Path, task: str, frames: int = FRAMES, *, seed: int | None = None, video_frames: int | None = None):
    for cam in calibration.CAMERAS:
        write_video(clip / cam / "video.mp4", video_frames or frames)
    pose = {"gripper_pose": np.zeros((frames, 7)), "gripper_matrix": np.tile(np.eye(4, dtype=np.float32), (frames, 1, 1)),
            "gripper_open": np.ones(frames), "save_stride": 1}
    with (clip / "pose.pkl").open("wb") as handle:
        pickle.dump(pose, handle)
    with (clip / "move_range.pkl").open("wb") as handle:
        pickle.dump({"movement_order": ["X+"]}, handle)
    (clip / "calibration.json").write_text(json.dumps({
        "frames": frames, "fps": 15.0, "cameras": list(calibration.CAMERAS),
        "seed": calibration.task_seed(task) if seed is None else seed}))
    np.save(clip / "commanded_matrix.npy", np.tile(np.eye(4, dtype=np.float32), (frames, 1, 1)))
    return clip


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    return make_clip(tmp_path_factory.mktemp("tmpl") / "GrabABagelTask", "GrabABagelTask")


def test_task_seed_matches_reference_clip_seed():
    assert calibration.task_seed("GrabABagelTask") == 346487266


def test_valid_clip(template):
    report = calibration.validate_clip(template, "GrabABagelTask", strokes=False)
    assert report.ok, report.errors
    assert report.frames == FRAMES


def test_wrong_task_seed(template):
    report = calibration.validate_clip(template, "MarkerInMugTask", strokes=False)
    assert not report.ok and any("seed" in e for e in report.errors)


def test_missing_required_file(tmp_path, template):
    import shutil

    clip = tmp_path / "GrabABagelTask"
    shutil.copytree(template, clip)
    (clip / "commanded_matrix.npy").unlink()
    report = calibration.validate_clip(clip, "GrabABagelTask", strokes=False)
    assert not report.ok and "commanded_matrix.npy" in report.errors[0]
    assert not calibration.validate_clip(tmp_path / "nope", "GrabABagelTask").ok


def test_video_frame_count_mismatch_and_truncated(tmp_path):
    clip = make_clip(tmp_path / "GrabABagelTask", "GrabABagelTask", video_frames=FRAMES - 2)
    report = calibration.validate_clip(clip, "GrabABagelTask", strokes=False)
    assert not report.ok and any("frames" in e for e in report.errors)
    clip = make_clip(tmp_path / "t2" / "GrabABagelTask", "GrabABagelTask")
    video = clip / "wrist_cam" / "video.mp4"
    video.write_bytes(video.read_bytes()[:200])
    report = calibration.validate_clip(clip, "GrabABagelTask", strokes=False)
    assert not report.ok and any("wrist_cam" in e for e in report.errors)


def test_shape_errors(tmp_path):
    clip = make_clip(tmp_path / "GrabABagelTask", "GrabABagelTask")
    np.save(clip / "commanded_matrix.npy", np.zeros((FRAMES + 1, 4, 4), dtype=np.float32))
    report = calibration.validate_clip(clip, "GrabABagelTask", decode=False, strokes=False)
    assert not report.ok and any("commanded_matrix" in e for e in report.errors)
    assert "video decode check skipped" in report.skipped


@pytest.mark.parametrize("slots,ok", [(12, True), (11, False)])
def test_stroke_check(monkeypatch, template, slots, ok):
    monkeypatch.setattr(calibration, "_load_stroke_planner", lambda: (lambda clip, seg_len: ([[0, 5]] * slots, None), None))
    report = calibration.validate_clip(template, "GrabABagelTask")
    assert report.ok is ok


def test_stroke_planner_loads_without_the_repository_on_the_path(tmp_path):
    """As in the Isaac env: syncworld_server imports cosmos_framework's command conversion, which the planner loader
    finds through the repository root it adds to sys.path."""
    probe = ("import sys\nsys.path.insert(0, sys.argv[1])\nfrom robolab_eval import calibration\n"
             "planner, reason = calibration._load_stroke_planner()\nassert planner is not None, reason\nprint('OK')\n")
    run = subprocess.run([sys.executable, "-I", "-B", "-c", probe, str(calibration.COMPONENT_ROOT)],
                         capture_output=True, text=True, cwd=tmp_path, timeout=120)
    assert run.returncode == 0 and run.stdout.strip() == "OK", run.stdout + run.stderr


def test_stroke_check_skipped_with_reason(monkeypatch, template):
    monkeypatch.setattr(calibration, "_load_stroke_planner", lambda: (None, "stroke check skipped: test"))
    report = calibration.validate_clip(template, "GrabABagelTask")
    assert report.ok and report.skipped == ["stroke check skipped: test"]


# ------------------------------------------------------------------------------------------------ recording
FAKE_RECORDER = r'''
import os, shutil, sys, time
args = sys.argv[1:]
task = args[args.index("--task") + 1]
root = args[args.index("--output-root") + 1]
with open(os.environ["FAKE_COUNT"], "a") as handle:
    handle.write(task + " " + os.environ.get("CUDA_VISIBLE_DEVICES", "") + "\n")
calls = sum(1 for line in open(os.environ["FAKE_COUNT"]) if line.split()[0] == task)
mode = os.environ.get("FAKE_MODE", "ok")
os.makedirs(os.path.join(root, "_robolab", task), exist_ok=True)
os.makedirs(os.path.join(root, "robot_assets"), exist_ok=True)
if mode == "hang":
    time.sleep(600)
if mode == "fail_first" and calls == 1:
    os.makedirs(os.path.join(root, task, "wrist_cam"), exist_ok=True)
    open(os.path.join(root, task, "pose.pkl"), "wb").close()  # a crash after pose.pkl: invalid clip
    sys.exit(1)
src = os.path.join(os.environ["FAKE_TEMPLATE_ROOT"], task)
shutil.copytree(src, os.path.join(root, task))
'''


@pytest.fixture
def recorder(tmp_path):
    script = tmp_path / "fake_record.py"
    script.write_text(FAKE_RECORDER)
    templates = tmp_path / "templates"
    for task in ("GrabABagelTask", "MarkerInMugTask", "MustardInLeftBinTask"):
        make_clip(templates / task, task)
    count = tmp_path / "calls.txt"
    count.write_text("")

    def spec(mode="ok", **kwargs):
        return calibration.RecorderSpec(
            python=sys.executable, script=script, log_dir=tmp_path / "logs",
            extra_env={"FAKE_MODE": mode, "FAKE_TEMPLATE_ROOT": str(templates), "FAKE_COUNT": str(count)},
            provenance={"component_git_rev": "test"}, poll_s=0.1, **kwargs)

    def calls():
        return [line.split() for line in count.read_text().splitlines()]

    return spec, calls


VALIDATE = {"strokes": False}


def test_lock_busy_and_stale(tmp_path):
    lock = calibration.acquire_lock(tmp_path, "GrabABagelTask")
    with pytest.raises(calibration.LockBusy):
        calibration.acquire_lock(tmp_path, "GrabABagelTask")
    calibration.release_lock(lock)
    assert not lock.exists()
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    import socket

    lock.write_text(json.dumps({"pid": dead.pid, "host": socket.gethostname(), "time": 0}))
    taken = calibration.acquire_lock(tmp_path, "GrabABagelTask")
    assert json.loads(taken.read_text())["pid"] != dead.pid
    calibration.release_lock(taken)
    lock.write_text(json.dumps({"pid": 1, "host": "another-host", "time": 0}))
    with pytest.raises(calibration.LockBusy):
        calibration.acquire_lock(tmp_path, "GrabABagelTask")


def test_record_installs_atomically(tmp_path, recorder):
    spec, calls = recorder
    root = tmp_path / "clips"
    root.mkdir()
    result = calibration.record_task(root, "GrabABagelTask", 3, spec(), validate_kwargs=VALIDATE, log=lambda m: None)
    assert result["status"] == "recorded", result
    assert calibration.validate_clip(root / "GrabABagelTask", "GrabABagelTask", strokes=False).ok
    prov = json.loads((root / "GrabABagelTask" / "provenance.json").read_text())
    assert prov["seed"] == calibration.task_seed("GrabABagelTask") and prov["gpu_index"] == 3
    assert calls() == [["GrabABagelTask", "3"]]
    assert list((root / ".staging").iterdir()) == []  # staging (incl. _robolab, robot_assets) removed
    assert list((root / ".locks").iterdir()) == []
    again = calibration.record_task(root, "GrabABagelTask", 3, spec(), validate_kwargs=VALIDATE, log=lambda m: None)
    assert again["status"] == "existing" and len(calls()) == 1


def test_record_retries_after_a_crash_and_quarantines_invalid(tmp_path, recorder):
    spec, calls = recorder
    root = tmp_path / "clips"
    (root / "GrabABagelTask").mkdir(parents=True)
    (root / "GrabABagelTask" / "pose.pkl").write_bytes(b"")  # an invalid partial copy
    result = calibration.record_task(root, "GrabABagelTask", 0, spec("fail_first", retries=1),
                                     validate_kwargs=VALIDATE, log=lambda m: None)
    assert result["status"] == "recorded", result
    assert [a["exit_code"] for a in result["attempts"]] == [1, 0]
    assert result["quarantined"] and Path(result["quarantined"]).is_dir()
    assert len(calls()) == 2


def test_record_timeout_terminates_and_fails(tmp_path, recorder):
    spec, _ = recorder
    root = tmp_path / "clips"
    root.mkdir()
    result = calibration.record_task(root, "GrabABagelTask", 0, spec("hang", retries=0, timeout_s=1.5, grace_s=5.0),
                                     validate_kwargs=VALIDATE, log=lambda m: None)
    assert result["status"] == "failed"
    assert result["attempts"][0]["timed_out"] and result["attempts"][0]["exit_code"] is not None
    assert not (root / "GrabABagelTask").exists()


def test_install_when_another_recorder_won(tmp_path, template):
    import shutil

    target = tmp_path / "GrabABagelTask"
    shutil.copytree(template, target)
    staged = tmp_path / "staged" / "GrabABagelTask"
    shutil.copytree(template, staged)
    status, report = calibration.install_clip(staged, target, "GrabABagelTask", strokes=False)
    assert status == "existing" and report.ok and staged.exists()


def test_ensure_clips_parallel_and_dry_run(tmp_path, recorder):
    spec, calls = recorder
    root = tmp_path / "clips"
    tasks = ["GrabABagelTask", "MarkerInMugTask", "MustardInLeftBinTask"]
    dry = calibration.ensure_clips(root, tasks, [0, 1], spec(), dry_run=True, validate_kwargs=VALIDATE, log=lambda m: None)
    assert {r["status"] for r in dry.values()} == {"would-record"} and calls() == []
    assert not root.exists()  # a dry run writes nothing
    results = calibration.ensure_clips(root, tasks, [0, 1], spec(), validate_kwargs=VALIDATE, log=lambda m: None)
    assert {r["status"] for r in results.values()} == {"recorded"}
    assert sorted(c[0] for c in calls()) == sorted(tasks) and {c[1] for c in calls()} <= {"0", "1"}
    results = calibration.ensure_clips(root, tasks, [0, 1], spec(), validate_kwargs=VALIDATE, log=lambda m: None)
    assert {r["status"] for r in results.values()} == {"valid"}


def test_ensure_clips_stop_interrupts(tmp_path, recorder):
    spec, _ = recorder
    stop = threading.Event()
    timer = threading.Timer(1.0, stop.set)
    timer.start()
    results = calibration.ensure_clips(tmp_path / "clips", ["GrabABagelTask"], [0], spec("hang", grace_s=5.0),
                                       stop=stop, validate_kwargs=VALIDATE, log=lambda m: None)
    timer.cancel()
    assert results["GrabABagelTask"]["status"] == "interrupted"
