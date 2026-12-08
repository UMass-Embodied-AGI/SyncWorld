#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Write the ``actions.npz`` the video evaluation reads into every episode leaf and calibration clip of a set.

The input is the episode layout of the training data (``docs/dataset_gripperhead.md``): directories holding
``<camera>/video.mp4`` and ``pose.pkl``, with a ``calibration/`` clip next to each episode. Each one gets
``actions.npz`` (``cosmos_framework.data.vfm.action.eval_actions``), built the way the training dataset builds
command actions:

  - a directory with ``physical_state.npz`` uses the controller's commands, aligned by its ``metadata.json`` /
    directory name, and a calibration clip is cut into its command strokes;
  - otherwise the actions are pseudo-commands derived from the recorded end-effector poses, and a calibration clip
    is segmented by its pose trajectory, subsampled every ``--calib-frame-interval`` frames.

``--calib-segments`` and ``--calib-seg-len`` must match the checkpoint (12 and 5 for the released one).

    PYTHONPATH=. python examples/prepare_eval_actions.py --eval-set <dir>
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

from cosmos_framework.data.vfm.action import command_actions, eval_actions
from cosmos_framework.data.vfm.action.calib_segments import build_calib_segment_indices
from cosmos_framework.data.vfm.action.datasets.gripperhead_fdm_dataset import (
    GripperheadFDMDataset,
    command_rows_to_steps,
    read_physical_state_commands,
)

GRIPPER_OPEN_THRESHOLD = 0.6  # the training dataset's gripper_open_threshold
COMMAND_FILE = "physical_state.npz"


def load_pose(directory: str) -> tuple[np.ndarray, np.ndarray]:
    """``<directory>/pose.pkl`` -> (gripper poses (T, 4, 4) float32, gripper open (T,) in {0, 1})."""
    with open(os.path.join(directory, "pose.pkl"), "rb") as f:
        d = pickle.load(f)
    mats = np.asarray(d["gripper_matrix"], dtype=np.float32)
    gopen = np.asarray(d.get("gripper_open", np.ones(len(mats))), dtype=np.float32)
    return mats, (gopen > GRIPPER_OPEN_THRESHOLD).astype(np.float32)


def video_frames(directory: str) -> int:
    """Decoded frame count shared by the camera videos of ``directory`` (ValueError if they disagree)."""
    import av

    counts = {}
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name, "video.mp4")
        if os.path.isfile(path):
            with av.open(path) as container:
                counts[name] = sum(1 for _ in container.decode(video=0))
    if not counts:
        raise FileNotFoundError(f"{directory}: no <camera>/video.mp4")
    if len(set(counts.values())) != 1:
        raise ValueError(f"{directory}: camera videos differ in length {counts}")
    return next(iter(counts.values()))


def pose_rows(mats: np.ndarray, gopen: np.ndarray) -> np.ndarray:
    """Per-frame pseudo-command rows of a pose trajectory."""
    steps = command_actions.pose_fallback_steps(
        np.asarray(mats, dtype=np.float64), np.asarray(gopen, dtype=np.float64), open_threshold=GRIPPER_OPEN_THRESHOLD
    )
    return eval_actions.rows_from_steps(steps, "expert", float(gopen[0]), len(mats))


def episode_rows(leaf: str) -> tuple[np.ndarray, str]:
    """An episode leaf's per-frame rows and their source."""
    mats, gopen = load_pose(leaf)
    ps = os.path.join(leaf, COMMAND_FILE)
    if not os.path.isfile(ps):
        return pose_rows(mats, gopen), eval_actions.SOURCE_PSEUDO
    md = GripperheadFDMDataset._rollout_metadata(leaf)
    stride = md.get("stride", 1)
    try:
        strided = stride is not None and int(stride) != 1
    except (TypeError, ValueError):
        strided = True
    if strided:
        raise ValueError(
            f"{leaf}: rollout saved at stride {stride!r}: its command rows do not describe frame-to-frame motion"
        )
    initial_open = float(gopen[0])
    action, split = read_physical_state_commands(ps)
    steps = command_rows_to_steps(action, split, len(mats), initial_open, ps)
    kind = GripperheadFDMDataset._command_rollout_kind(leaf, md)
    return eval_actions.rows_from_steps(steps, kind, initial_open, len(mats)), eval_actions.SOURCE_COMMAND


def calibration_rows(
    calib_dir: str, seg_len: int, segments: int, frame_interval: int
) -> tuple[np.ndarray, str, list[list[int]]]:
    """A calibration clip's per-frame rows, their source and its ``segments`` slots of ``seg_len`` frames."""
    mats, gopen = load_pose(calib_dir)
    T = video_frames(calib_dir)
    efficient = int(segments) == 6
    ps = os.path.join(calib_dir, COMMAND_FILE)
    if os.path.isfile(ps):
        initial_open = float(gopen[0])
        action, split = read_physical_state_commands(ps)
        steps = command_rows_to_steps(action, split, T, initial_open, ps)  # one command row per video frame
        slots = command_actions.calib_command_segments(action, int(seg_len), efficient=efficient)
        return (eval_actions.rows_from_steps(steps, "calibration", initial_open, T), eval_actions.SOURCE_COMMAND, slots)
    move_order = None
    mrp = os.path.join(calib_dir, "move_range.pkl")
    if os.path.isfile(mrp):
        try:
            with open(mrp, "rb") as f:
                move_order = pickle.load(f).get("movement_order")
        except Exception:
            move_order = None
    n = min(len(mats), T)
    sub = list(range(0, n, int(frame_interval))) or [0]
    seg_lists = build_calib_segment_indices(mats[sub], int(seg_len), efficient, move_order, positive_body_actions=False)
    slots = [[sub[i] for i in seg] for seg in seg_lists]
    return pose_rows(mats, gopen), eval_actions.SOURCE_PSEUDO, slots


def prepare(
    eval_set: str,
    *,
    calib_dirname: str = "calibration",
    seg_len: int = 5,
    segments: int = 12,
    frame_interval: int = 3,
    overwrite: bool = False,
) -> dict:
    """Write ``actions.npz`` into every directory with a ``pose.pkl`` under ``eval_set``. Returns the counts per
    kind and source, and under ``"errors"`` the directories that got no file, with the reason."""
    counts: dict = {}
    errors: dict[str, str] = {}
    for dirpath, _dirnames, filenames in sorted(os.walk(eval_set)):
        if "pose.pkl" not in filenames:
            continue
        if not overwrite and eval_actions.FILE_NAME in filenames:
            counts["kept"] = counts.get("kept", 0) + 1
            continue
        try:
            if os.path.basename(dirpath) == calib_dirname:
                rows, source, slots = calibration_rows(dirpath, seg_len, segments, frame_interval)
                eval_actions.write(dirpath, rows, source, calib_frames=slots)
                key = f"calibration/{source}"
            else:
                rows, source = episode_rows(dirpath)
                eval_actions.write(dirpath, rows, source)
                key = f"episode/{source}"
        except Exception as e:  # unreadable or inconsistent files: list the directory, keep walking
            errors[dirpath] = repr(e)
            continue
        counts[key] = counts.get(key, 0) + 1
    if errors:
        counts["errors"] = errors
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-set", required=True, help="dir searched recursively for directories with pose.pkl")
    ap.add_argument("--calib-dirname", default="calibration", help="calibration clip dir name")
    ap.add_argument(
        "--calib-segments",
        type=int,
        default=12,
        choices=[6, 12],
        help="calibration slots: 12 = both directions of each DoF, 6 = one direction",
    )
    ap.add_argument("--calib-seg-len", type=int, default=5, help="frames per calibration slot")
    ap.add_argument(
        "--calib-frame-interval",
        type=int,
        default=3,
        help="subsampling stride of a calibration clip without commands before its pose segmentation",
    )
    ap.add_argument("--overwrite", action="store_true", help="rewrite existing actions.npz files")
    args = ap.parse_args(argv)
    if not os.path.isdir(args.eval_set):
        sys.exit(f"--eval-set {args.eval_set} is not a directory")
    counts = prepare(
        args.eval_set,
        calib_dirname=args.calib_dirname,
        seg_len=args.calib_seg_len,
        segments=args.calib_segments,
        frame_interval=args.calib_frame_interval,
        overwrite=args.overwrite,
    )
    errors = counts.pop("errors", {})
    if not counts and not errors:
        sys.exit(f"no directory with pose.pkl under {args.eval_set}")
    for key, n in sorted(counts.items()):
        print(f"{key:28s} {n}")
    for path, reason in errors.items():
        print(f"no {eval_actions.FILE_NAME}: {path}: {reason}", file=sys.stderr)
    if errors:
        sys.exit(f"no {eval_actions.FILE_NAME} for {len(errors)} of {len(errors) + sum(counts.values())} directories")


if __name__ == "__main__":
    main()
