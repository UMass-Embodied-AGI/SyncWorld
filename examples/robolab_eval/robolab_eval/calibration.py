# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Calibration clips: validation (CPU) and automatic recording of missing clips (Isaac Sim subprocess).

A clip is ``<calibration_root>/<Task>/`` written by the harness recorder (``record_calibration.py``):
three camera videos, ``pose.pkl`` (measured poses), ``commanded_matrix.npy`` (commanded targets, written last),
``move_range.pkl`` and ``calibration.json``. The world-model server reads the clip BY PATH, so the harness and
the server must see it at the same absolute path. Recording goes to a staging directory under a per-task lock,
is validated, and is installed with one atomic rename, so no worker ever sees a partial clip.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from robolab_eval.config import COMPONENT_ROOT, REPO_ROOT

CAMERAS = ("over_shoulder_left_camera", "over_shoulder_right_camera", "wrist_cam")
EXPECTED_FILES = ("move_range.pkl", "calibration.json")
STROKE_SLOTS = 12


class ValidatorUnavailable(RuntimeError):
    """The environment lacks what validation needs (numpy, a video decoder)."""


def task_seed(task: str) -> int:
    """The recorder's sweep seed for ``task`` (same rule as the harness)."""
    return int(hashlib.sha256(task.encode()).hexdigest()[:8], 16)


@dataclass
class ClipReport:
    task: str
    path: str
    ok: bool = True
    frames: int | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def fail(self, message: str) -> None:
        self.ok = False
        self.errors.append(message)

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


# ------------------------------------------------------------------------------------------------ videos
def count_frames(path: Path, *, fast: bool = False) -> tuple[int, str]:
    """Decoded frame count of an mp4 and the decoder used.

    Prefers imageio v3 + PyAV (the server's decoder), then OpenCV decoding, then imageio-ffmpeg. With ``fast``
    OpenCV's container frame count is accepted without decoding.
    """
    errors = []
    if not fast:
        try:
            import imageio.v3 as iio

            try:
                import av  # noqa: F401
            except ImportError:
                raise ImportError("PyAV not installed") from None
            return sum(1 for _ in iio.imiter(str(path), plugin="pyav")), "imageio-pyav"
        except ImportError as error:
            errors.append(str(error))
    try:
        import cv2

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise OSError(f"OpenCV cannot open {path}")
        try:
            if fast:
                return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), "opencv-container"
            count = 0
            while cap.grab():
                count += 1
            return count, "opencv-decode"
        finally:
            cap.release()
    except ImportError as error:
        errors.append(str(error))
    try:
        import imageio_ffmpeg

        frames, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
        return int(frames), "imageio-ffmpeg"
    except ImportError as error:
        errors.append(str(error))
    raise ValidatorUnavailable(f"no video decoder available ({'; '.join(errors)})")


def _load_stroke_planner():
    """``syncworld_server.robolab_commands.calib_command_plan`` or None (with the reason) when unavailable."""
    for root in (str(COMPONENT_ROOT), str(REPO_ROOT)):  # syncworld_server, and the cosmos_framework it imports
        if root not in sys.path:
            sys.path.append(root)
    try:
        from syncworld_server.robolab_commands import calib_command_plan
    except Exception as error:  # ImportError, or a missing scipy inside it
        return None, f"stroke check skipped: syncworld_server.robolab_commands unavailable ({type(error).__name__}: {error})"
    return calib_command_plan, None


# ------------------------------------------------------------------------------------------------ validation
def validate_clip(clip: Path, task: str, *, cameras: tuple[str, ...] = CAMERAS, decode: bool = True,
                  fast: bool = False, strokes: bool = True) -> ClipReport:
    """Check a clip directory (CPU only)."""
    report = ClipReport(task=task, path=str(clip))
    if not clip.is_dir():
        report.fail("clip directory missing")
        return report
    required = (*(f"{cam}/video.mp4" for cam in cameras), "pose.pkl", "commanded_matrix.npy")
    missing = [rel for rel in required if not (clip / rel).is_file()]
    if missing:
        report.fail(f"missing required file(s): {', '.join(missing)}")
        return report
    for rel in EXPECTED_FILES:
        if not (clip / rel).is_file():
            report.warnings.append(f"{rel} absent")
    try:
        import numpy as np
    except ImportError as error:  # an environment problem, not a clip defect: never quarantine because of it
        raise ValidatorUnavailable("numpy is required to validate pose.pkl / commanded_matrix.npy") from error
    try:
        with (clip / "pose.pkl").open("rb") as handle:
            pose = pickle.load(handle)
        commanded = np.load(clip / "commanded_matrix.npy", allow_pickle=False)
    except Exception as error:
        report.fail(f"cannot load pose.pkl / commanded_matrix.npy: {type(error).__name__}: {error}")
        return report
    try:
        frames = int(np.asarray(pose["gripper_matrix"]).shape[0])
        shapes = {
            "gripper_pose": (np.asarray(pose["gripper_pose"]).shape, (frames, 7)),
            "gripper_matrix": (np.asarray(pose["gripper_matrix"]).shape, (frames, 4, 4)),
            "gripper_open": (np.asarray(pose["gripper_open"]).shape, (frames,)),
        }
    except (KeyError, TypeError, IndexError) as error:
        report.fail(f"pose.pkl lacks the expected arrays: {error}")
        return report
    for name, (got, want) in shapes.items():
        if tuple(got) != want:
            report.fail(f"pose.pkl {name} has shape {tuple(got)}, expected {want}")
    if tuple(commanded.shape) != (frames, 4, 4):
        report.fail(f"commanded_matrix.npy has shape {tuple(commanded.shape)}, expected {(frames, 4, 4)}")
    report.frames = frames
    meta_path = clip / "calibration.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text())
        except json.JSONDecodeError as error:
            report.fail(f"calibration.json is not JSON: {error}")
            meta = {}
        if "seed" in meta and meta["seed"] != task_seed(task):
            report.fail(f"calibration.json seed {meta['seed']} != task_seed({task}) {task_seed(task)}: wrong task's clip?")
        if "frames" in meta and meta["frames"] != frames:
            report.fail(f"calibration.json frames {meta['frames']} != pose frames {frames}")
        if "fps" in meta and float(meta["fps"]) != 15.0:
            report.fail(f"calibration.json fps {meta['fps']} != 15")
        if "cameras" in meta and not set(cameras) <= set(meta["cameras"]):
            report.fail(f"calibration.json cameras {meta['cameras']} lack {list(cameras)}")
    if decode:
        for cam in cameras:
            try:
                count, decoder = count_frames(clip / cam / "video.mp4", fast=fast)
            except ValidatorUnavailable:
                raise
            except Exception as error:
                report.fail(f"{cam}/video.mp4 does not decode: {type(error).__name__}: {error}")
                continue
            if count != frames:
                report.fail(f"{cam}/video.mp4 has {count} frames ({decoder}), pose.pkl has {frames}")
    else:
        report.skipped.append("video decode check skipped")
    if strokes and report.ok:
        planner, reason = _load_stroke_planner()
        if planner is None:
            report.skipped.append(reason)
        else:
            try:
                slots, _ = planner(clip, seg_len=5)
                if len(slots) != STROKE_SLOTS:
                    report.fail(f"{len(slots)} command strokes found, expected {STROKE_SLOTS}")
            except Exception as error:
                report.fail(f"command stroke plan failed: {type(error).__name__}: {error}")
    return report


# ------------------------------------------------------------------------------------------------ locking
LOCK_DIR = ".locks"
STAGING_DIR = ".staging"


class LockBusy(RuntimeError):
    """Another live recorder holds the task's lock."""


def acquire_lock(root: Path, task: str) -> Path:
    """O_EXCL lock ``<root>/.locks/<task>.lock``; a lock whose pid is dead on this host is taken over."""
    import os
    import socket
    import time

    from robolab_eval.procs import pid_alive

    lock = root / LOCK_DIR / f"{task}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "time": time.time()}).encode()
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                holder = json.loads(lock.read_text())
            except (OSError, json.JSONDecodeError):
                holder = {}
            same_host = holder.get("host") == socket.gethostname()
            if same_host and isinstance(holder.get("pid"), int) and not pid_alive(holder["pid"]):
                lock.unlink(missing_ok=True)  # stale: its owner died on this host
                continue
            raise LockBusy(f"{task}: clip is being recorded by {holder or 'an unknown process'} ({lock})") from None
        with os.fdopen(fd, "wb") as handle:
            handle.write(body)
        return lock
    raise LockBusy(f"{task}: could not take {lock}")


def release_lock(lock: Path) -> None:
    import os

    try:
        holder = json.loads(lock.read_text())
    except (OSError, json.JSONDecodeError):
        return
    if holder.get("pid") == os.getpid():
        lock.unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------------ install
def install_clip(staged: Path, target: Path, task: str, **validate_kwargs) -> tuple[str, ClipReport]:
    """Atomically move a validated staged clip to ``target``; if another recorder won, validate theirs.

    Returns ("installed" | "existing", report of the clip now at ``target``).
    """
    import errno
    import os

    try:
        os.replace(staged, target)
        return "installed", validate_clip(target, task, **validate_kwargs)
    except OSError as error:
        if error.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.EISDIR):
            raise
    return "existing", validate_clip(target, task, **validate_kwargs)


def quarantine(target: Path) -> Path | None:
    """Move an invalid clip aside (never delete it) so a new one can be installed."""
    import os
    import time

    if not target.exists():
        return None
    aside = target.with_name(f"{target.name}.invalid-{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}")
    os.replace(target, aside)
    return aside


# ------------------------------------------------------------------------------------------------ recording
@dataclass
class RecorderSpec:
    python: str
    script: Path
    log_dir: Path
    timeout_s: float = 90 * 60.0
    retries: int = 2
    grace_s: float = 60.0
    extra_env: dict[str, str] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    gpu_info: dict[int, dict[str, Any]] = field(default_factory=dict)
    lock_wait_s: float = 3 * 3600.0
    poll_s: float = 5.0

    def command(self, task: str, staging: Path) -> list[str]:
        return [self.python, "-B", str(self.script), "--headless", "--device", "cuda:0", "--task", task,
                "--output-root", str(staging)]


def _clean_staging(staging: Path, root: Path) -> None:
    import shutil

    base = (root / STAGING_DIR).resolve()
    resolved = staging.resolve()
    if resolved.parent == base and resolved.name and resolved.exists():
        shutil.rmtree(resolved)


def record_task(root: Path, task: str, gpu: int, spec: RecorderSpec, *, stop=None,
                validate_kwargs: dict[str, Any] | None = None, log=print) -> dict[str, Any]:
    """Record one task's clip on ``gpu`` unless a valid clip appears first. Returns a result record."""
    import os
    import time

    from robolab_eval import procs

    validate_kwargs = validate_kwargs or {}
    target = root / task
    stopped = stop.is_set if stop is not None else (lambda: False)
    waited = 0.0
    while True:
        existing = validate_clip(target, task, **validate_kwargs)
        if existing.ok:
            return {"task": task, "status": "existing", "report": existing.to_json()}
        try:
            lock = acquire_lock(root, task)
            break
        except LockBusy as busy:
            if waited == 0.0:
                log(f"[calibration] {busy}; waiting")
            if stopped() or waited > spec.lock_wait_s:
                return {"task": task, "status": "failed", "error": str(busy)}
            time.sleep(spec.poll_s)
            waited += spec.poll_s
    try:
        existing = validate_clip(target, task, **validate_kwargs)
        if existing.ok:
            return {"task": task, "status": "existing", "report": existing.to_json()}
        attempts = []
        for attempt in range(1, spec.retries + 2):
            if stopped():
                return {"task": task, "status": "interrupted", "attempts": attempts}
            staging = root / STAGING_DIR / f"{task}.{os.getpid()}.{attempt}"
            staging.mkdir(parents=True, exist_ok=False)
            log_path = spec.log_dir / f"{task}.log"
            env = procs.child_env({"CUDA_VISIBLE_DEVICES": str(gpu), "OMNI_KIT_ACCEPT_EULA": "YES",
                                   "PYTHONNOUSERSITE": "1", **spec.extra_env})
            started = time.time()
            log(f"[calibration] {task}: recording on GPU {gpu} (attempt {attempt}), log {log_path}")
            proc = procs.spawn(spec.command(task, staging), env=env, log_path=log_path)
            code = procs.wait_exit(proc, spec.timeout_s, stop_check=stopped)
            timed_out = code is None
            if timed_out:
                code = procs.terminate(proc, grace_s=spec.grace_s)
            record = {"attempt": attempt, "exit_code": code, "timed_out": timed_out and not stopped(),
                      "interrupted": stopped(), "wall_s": round(time.time() - started, 1)}
            report = validate_clip(staging / task, task, **validate_kwargs)
            record["report"] = report.to_json()
            attempts.append(record)
            if report.ok:
                prov = {**spec.provenance, "task": task, "seed": task_seed(task), "gpu_index": gpu,
                        "gpu": spec.gpu_info.get(gpu, {}), "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "recorder_wall_s": record["wall_s"], "recorder_exit_code": code}
                (staging / task / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
                aside = None
                if target.exists():
                    aside = quarantine(target)
                    log(f"[calibration] {task}: moved the invalid clip aside to {aside}")
                status, final = install_clip(staging / task, target, task, **validate_kwargs)
                _clean_staging(staging, root)
                result = {"task": task, "status": "recorded" if status == "installed" else "existing",
                          "attempts": attempts, "report": final.to_json(), "quarantined": str(aside) if aside else None}
                if not final.ok:
                    result["status"] = "failed"
                    result["error"] = f"installed clip does not validate: {final.errors}"
                return result
            log(f"[calibration] {task}: attempt {attempt} failed (exit {code}, timed out {timed_out}): {report.errors}")
            _clean_staging(staging, root)
        return {"task": task, "status": "interrupted" if stopped() else "failed", "attempts": attempts,
                "error": f"no valid clip after {len(attempts)} attempt(s)"}
    finally:
        release_lock(lock)


def check_clips(root: Path, tasks: list[str], **validate_kwargs) -> dict[str, ClipReport]:
    """Validate the clips of ``tasks``."""
    return {task: validate_clip(root / task, task, **validate_kwargs) for task in tasks}


def ensure_clips(root: Path, tasks: list[str], gpus: list[int], spec: RecorderSpec, *, stop=None,
                 dry_run: bool = False, validate_kwargs: dict[str, Any] | None = None,
                 log=print) -> dict[str, dict[str, Any]]:
    """Validate the clips of ``tasks`` (all configured "clip") and record the missing / invalid ones.

    One recorder per GPU at a time (one Kit per task), tasks spread over ``gpus``. Interruptible via ``stop``.
    """
    import queue as queue_mod
    import threading

    validate_kwargs = validate_kwargs or {}
    if not dry_run:
        root.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    todo: list[str] = []
    for task in tasks:
        report = validate_clip(root / task, task, **validate_kwargs)
        if report.ok:
            results[task] = {"task": task, "status": "valid", "report": report.to_json()}
        else:
            todo.append(task)
            results[task] = {"task": task, "status": "would-record" if dry_run else "pending",
                             "report": report.to_json()}
            log(f"[calibration] {task}: {'; '.join(report.errors)} -> {'would record' if dry_run else 'record'}")
    if dry_run or not todo:
        return results
    if not gpus:
        for task in todo:
            results[task] = {**results[task], "status": "failed", "error": "no GPU given for recording"}
        return results
    stop = stop or threading.Event()
    work: queue_mod.Queue[str] = queue_mod.Queue()
    for task in todo:
        work.put(task)

    def runner(gpu: int) -> None:
        while not stop.is_set():
            try:
                task = work.get_nowait()
            except queue_mod.Empty:
                return
            try:
                results[task] = record_task(root, task, gpu, spec, stop=stop, validate_kwargs=validate_kwargs, log=log)
            except Exception as error:  # keep the other GPUs going; report this task
                results[task] = {"task": task, "status": "failed", "error": f"{type(error).__name__}: {error}"}
            log(f"[calibration] {task}: {results[task]['status']}")

    threads = [threading.Thread(target=runner, args=(gpu,), daemon=True) for gpu in gpus[: len(todo)]]
    for thread in threads:
        thread.start()
    try:
        while any(thread.is_alive() for thread in threads):
            for thread in threads:
                thread.join(timeout=0.5)
    except KeyboardInterrupt:
        stop.set()
        for thread in threads:
            thread.join()
        raise
    return results
