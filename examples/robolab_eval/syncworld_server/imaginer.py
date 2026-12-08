# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Request -> conditioning -> closed-loop rounds -> reply, for a command-trained multi-view (1536x384 strip) checkpoint.

A request (protocol ``syncworld_imagine_v2``) carries a window of L real frames per camera (all of them, or the sparse
``frame_indices`` the history reads), their measured poses, commanded targets and gripper labels, and a plan of n steps
(targets + gripper). The reply holds n predicted canvases and the per-camera cells cut from them. Plans longer than
16 steps run closed-loop rounds: round r conditions on round r-1's predicted frames.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from syncworld_server import multiview, robolab_commands
from syncworld_server.rollout import CAPTION, ConditioningConfig, gen_window

FRAMES_PREFIX = "frames__"
FRAME_INDICES_KEY = "frame_indices"
DEFAULT_CAMERAS = ("over_shoulder_left_camera", "over_shoulder_right_camera", "wrist_cam")
COMMAND_CALIBRATIONS = ("clip", "null")
CALIB_CACHE = 4  # calibration clips kept in memory as tiled canvases + action blocks (oldest dropped first)


def _scalar(value) -> str:
    return str(np.asarray(value).reshape(()).item())


class SyncWorldImaginer:
    """Serves one loaded model. ``ev`` is the official eval module (``build_fdm_batch_multiitem``, ``_to_u8``,
    ``build_null_calib_items``, ``history_indices``); ``model`` exposes ``generate_samples_from_batch`` and
    ``decode``. Canvases come from the training tiler, which keeps per-call state: the server runs one ``imagine`` at
    a time."""

    def __init__(self, model, ev, *, cameras=DEFAULT_CAMERAS, config: ConditioningConfig | None = None,
                 command_calibration: str = "clip", model_name: str = "", checkpoint: str = "",
                 device: str = "cuda", log=None) -> None:
        if command_calibration not in COMMAND_CALIBRATIONS:
            raise ValueError(f"command_calibration must be one of {COMMAND_CALIBRATIONS}, got {command_calibration!r}")
        self.model, self.ev = model, ev
        self.config = config or ConditioningConfig()
        self.cameras = list(cameras)
        if len(self.cameras) != len(multiview.ROLES):
            raise ValueError(f"need {len(multiview.ROLES)} cameras (tp0 tp1 wrist), got {self.cameras}")
        self.role_of = dict(zip(self.cameras, multiview.ROLES))
        self.mv = multiview.strip_tiler()
        self.command_calibration = command_calibration
        self.model_name = model_name
        self.checkpoint = checkpoint
        self.device = device
        self.calib_cache: dict[str, tuple] = {}
        self.log = log or (lambda message: None)

    def conditioning(self) -> dict[str, Any]:
        return expected_conditioning(self.cameras, self.config, self.command_calibration)

    # -------------------------------------------------------------- inputs
    def _canvas(self, frames: dict[str, np.ndarray]):
        """``(T, 3, H, W)`` canvas in [-1, 1] of ``frames`` (role -> (T, H, W, 3) uint8)."""
        frames = {role: np.ascontiguousarray(f[..., :3]) for role, f in frames.items()}
        canvas = multiview.tile(self.mv, frames)  # (C,T,H,W) uint8
        return canvas.to(self.device).permute(1, 0, 2, 3).float().div_(255.0).mul_(2).sub_(1)

    def _calibration_items(self, calibration: str | None, ep_frames) -> tuple[list, list, str]:
        if calibration is None or self.command_calibration == "null":
            vids, acts = self.ev.build_null_calib_items(_NullCalibArgs(self.config), self.device, ep_frames)
            return vids, acts, "null"
        source = Path(calibration)
        if not source.is_dir():
            raise ValueError(f"calibration clip {calibration} is not a directory on the server host")
        stamps = [p.stat().st_mtime_ns for p in source.rglob("*") if p.is_file()]
        if not stamps:
            raise ValueError(f"calibration clip {calibration} holds no files")
        key = f"{source.resolve()}|{max(stamps)}|command"
        if key not in self.calib_cache:
            vids, acts = self._command_calibration_items(source)
            while len(self.calib_cache) >= CALIB_CACHE:
                self.calib_cache.pop(next(iter(self.calib_cache)))
            self.calib_cache[key] = (vids, acts)
            self.log(f"calibration {calibration} (commanded targets): {len(vids)} segments")
        vids, acts = self.calib_cache[key]
        return vids, acts, str(source)

    def _command_calibration_items(self, source: Path) -> tuple[list, list]:
        """The clip's 12 command slots: video items tiled with the strip tiler, action blocks = the commands between
        the slot's frames."""
        import torch

        c = self.config
        for name in ("pose.pkl", "commanded_matrix.npy"):
            if not (source / name).is_file():
                raise ValueError(f"calibration clip {source} has no {name} (command conditioning needs the commanded "
                                 f"targets the harness calibration recorder writes)")
        slots, cmds = robolab_commands.calib_command_plan(source, seg_len=c.calib_seg_len)
        if len(slots) != c.calib_segments:
            raise ValueError(f"calibration clip {source}: {len(slots)} command slots, the model takes {c.calib_segments}")
        videos = multiview.clip_videos(source, self.role_of)
        main = videos[multiview.ROLES[0]]
        for role, frames in videos.items():
            if len(frames) != len(main):
                raise ValueError(f"calibration clip {source}: camera {role} has {len(frames)} frames but the main "
                                 f"camera has {len(main)}")
        if len(main) != len(cmds.steps) + 1:
            raise ValueError(f"calibration clip {source}: {len(main)} frames but {len(cmds.steps) + 1} poses")
        vids = [multiview.tile(self.mv, videos, frames).to(self.device) for frames in slots]
        acts = [torch.from_numpy(np.ascontiguousarray(cmds.item(frames))) for frames in slots]
        return vids, acts

    def _dense_frames(self, frames: dict[str, np.ndarray], indices: np.ndarray, length: int,
                      steps: int) -> dict[str, np.ndarray]:
        """The ``length``-frame window from the frames at ``indices``: every frame a round's sparse history reads
        must be among them (checked); the others are filled with the next sent frame and never read."""
        c = self.config
        indices = indices.astype(np.int64).reshape(-1)
        if (len(indices) == 0 or np.any(np.diff(indices) <= 0) or indices[0] < 0 or indices[-1] != length - 1
                or any(len(f) != len(indices) for f in frames.values())):
            raise ValueError(f"frame_indices must rise to the last of {length} frames and match the frames sent")
        rounds = max(1, math.ceil(steps / c.num_pred_frames))
        needed = set()
        for r in range(rounds):
            anchor = length - 1 + r * c.num_pred_frames
            history = self.ev.history_indices(anchor, anchor + 1, c.num_history_frames, c.history_frame_stride)
            needed.update(i for i in history if i < length)
        missing = sorted(needed - set(indices.tolist()))
        if missing:
            raise ValueError(f"frames {missing[:8]} of the window are read by the history but were not sent")
        source = np.searchsorted(indices, np.arange(length))  # the next sent frame for every index
        return {role: f[source] for role, f in frames.items()}

    # -------------------------------------------------------------- rollout
    def imagine(self, arrays: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        import torch

        c = self.config
        timing: dict[str, float] = {}
        t0 = time.monotonic()
        source_mode = arrays.get("action_source")
        if source_mode is not None and _scalar(source_mode) != "command":
            raise ValueError(f"action_source {_scalar(source_mode)!r} is not served: this server runs command-trained "
                             f"checkpoints only (action_source 'command')")
        missing = [FRAMES_PREFIX + cam for cam in self.cameras if FRAMES_PREFIX + cam not in arrays]
        missing += [k for k in ("poses", "gripper_open", "plan_poses", "plan_gripper_open", "commanded_poses",
                                "plan_targets") if k not in arrays]
        if missing:
            raise ValueError(f"command conditioning needs {missing} in the request (syncworld_imagine_v2 clients "
                             "send them)")
        frames = {self.role_of[cam]: arrays[FRAMES_PREFIX + cam] for cam in self.cameras}
        poses = np.asarray(arrays["poses"], np.float64)
        if FRAME_INDICES_KEY in arrays:  # sparse frames: rebuild the window (unread frames are never used)
            frames = self._dense_frames(frames, np.asarray(arrays[FRAME_INDICES_KEY]), len(poses),
                                        len(np.asarray(arrays["plan_poses"])))
        gripper = np.asarray(arrays["gripper_open"], np.float64).reshape(-1)
        plan_poses = np.asarray(arrays["plan_poses"], np.float64)
        plan_gripper = np.asarray(arrays["plan_gripper_open"], np.float64).reshape(-1)
        length, steps = len(poses), len(plan_poses)
        lengths = {role: len(f) for role, f in frames.items()}
        if set(lengths.values()) != {length} or len(gripper) != length or len(plan_gripper) != steps or steps < 1:
            raise ValueError(f"inconsistent request: frames {lengths}, poses {length}, gripper {len(gripper)}, "
                             f"plan {steps}/{len(plan_gripper)}")
        P = c.num_pred_frames
        rounds = math.ceil(steps / P)
        # The episode: the real frames, then the last frame repeated for the future (the current+future item
        # conditions only on its first latent frame, which a causal VAE encodes from the current frame alone).
        ep_np = {role: np.concatenate([f, np.repeat(f[-1:], rounds * P, axis=0)]) for role, f in frames.items()}
        ep_frames = self._canvas(ep_np)
        calib = arrays.get("calibration_dir")
        calib = None if calib is None else _scalar(calib)
        # every command of the timeline: real frames, plan, held last target
        cmds = robolab_commands.request_commands(
            poses, np.asarray(arrays["commanded_poses"], np.float64), gripper,
            np.asarray(arrays["plan_targets"], np.float64), plan_gripper, total=int(ep_frames.shape[0]) - 1)
        calib_v, calib_a, calib_used = self._calibration_items(calib, ep_frames)
        timing["prepare_s"] = time.monotonic() - t0
        gen_frames = ep_frames.clone()
        predicted = []
        t1 = time.monotonic()
        for r in range(rounds):
            start = (length - 1) + r * P
            pred_u8 = gen_window(self.ev, self.model, ep_frames, gen_frames, cmds, CAPTION, calib_v, calib_a,
                                 start, c, self.device)
            for i in range(pred_u8.shape[0]):  # closed-loop write-back
                fr = pred_u8[i].astype(np.float32) / 255.0 * 2.0 - 1.0
                gen_frames[start + i] = torch.from_numpy(fr).permute(2, 0, 1).to(gen_frames)
            predicted.extend(pred_u8[1:])  # drop the conditioning current frame of every round
        timing["generate_s"] = time.monotonic() - t1
        canvas = np.stack(predicted[:steps])  # (steps, H, W, 3)
        reply = {"canvas": canvas}
        for camera, role in self.role_of.items():
            reply[FRAMES_PREFIX + camera] = multiview.crop_slot(canvas, role)
        timing.update(rounds=float(rounds), frames_in=float(length), history_real=float(min(
            c.num_history_frames, (length - 1) // c.history_frame_stride)), calibration=float(calib_used != "null"),
            seed=float(c.seed), total_s=time.monotonic() - t0)
        timing.update(command=1.0, commands_clipped=cmds.clipped_share)
        return reply, timing


class _NullCalibArgs:
    """The fields ``build_null_calib_items`` reads."""

    def __init__(self, config: ConditioningConfig) -> None:
        self.calib_seg_len = config.calib_seg_len
        self.calib_segments = config.calib_segments
        self.action_rot_format = config.action_rot_format


def expected_conditioning(cameras, config: ConditioningConfig | None = None,
                          command_calibration: str = "clip") -> dict[str, Any]:
    """The conditioning record (``/info``, the registry entry and each episode's ``world_model_server.json``)."""
    c = config or ConditioningConfig()
    return {
        "tier": multiview.TIER, "canvas_wh": list(multiview.CANVAS_WH), "slots": [list(r) for r in multiview.SLOTS],
        "roles": dict(zip(cameras, multiview.ROLES)), "caption": CAPTION,
        "history": [c.num_history_frames, c.history_frame_stride, c.history_pad_mode],
        "calibration": [c.calib_segments, c.calib_seg_len, c.calib_frame_interval, bool(c.calib_positive_actions)],
        "action": [c.action_convention, c.action_rot_format, c.action_trans_scale, c.action_rot_scale, c.action_norm],
        "sampling": [c.action_cfg_scale, c.action_null_scope, c.num_steps, c.shift, c.seed],
        "pred_frames": c.num_pred_frames, "fps": c.fps,
        "commands": {**robolab_commands.describe(), "calibration": command_calibration},
    }
