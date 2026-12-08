# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""examples/prepare_eval_actions.py: actions.npz holds the command actions the training dataset builds.

A leaf with ``physical_state.npz`` uses its commands (aligned by the rollout kind); a leaf without it uses
pose-derived pseudo-commands; a calibration clip with commands is cut into its command strokes, one without into its
pose segmentation. The evaluation then feeds exactly these action blocks.
"""

from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import prepare_eval_actions as pea  # noqa: E402
from eval_gripperhead_fdm_rollout_multiview_test import CAM, load_eval_module, run_main  # noqa: E402

from cosmos_framework.data.vfm.action import command_actions, eval_actions  # noqa: E402
from cosmos_framework.data.vfm.action.calib_segments import build_calib_segment_indices  # noqa: E402
from cosmos_framework.data.vfm.action.datasets import gripperhead_fdm_dataset_eval_tiler_test as fx  # noqa: E402
from cosmos_framework.data.vfm.action.datasets.gripperhead_fdm_dataset import GripperheadFDMDataset  # noqa: E402

T_EP = fx.T_EP
# calibration clip: 12 single-dim strokes, each STROKE rows followed by a PAUSE
STROKE, PAUSE = 5, 3
STROKE_ORDER = ((2, 1), (2, -1), (0, 1), (0, -1), (1, 1), (1, -1), (4, 1), (4, -1), (5, -1), (5, 1), (3, 1), (3, -1))
T_CAL = len(STROKE_ORDER) * (STROKE + PAUSE)
FRAMES = ([0, 1, 2, 3], [0, 0, 0, 3, 6, 9], [5, 6, 7, 8, 9, 10, 11], [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 39])


def episode_command_rows(T: int, *, width: int = 12, seed: int = 0) -> np.ndarray:
    """Smooth normalized OSC_POSE commands (some beyond +-1, which the converter clips) and a gripper toggling every
    15 rows (-1 open, +1 close); PandaOmron rows carry base 0 / mode -1."""
    rng = np.random.default_rng(seed)
    a = np.zeros((T, width), dtype=np.float32)
    a[:, :6] = np.clip(np.cumsum(rng.normal(0.0, 0.2, (T, 6)), axis=0) * 0.4, -1.3, 1.3)
    a[:, 6] = np.where((np.arange(T) // 15) % 2 == 0, -1.0, 1.0)
    if width == 12:
        a[:, 11] = -1.0
    return a


def calibration_command_rows(width: int = 12, value: float = 0.4) -> np.ndarray:
    rows = []
    for dim, sign in STROKE_ORDER:
        for _ in range(STROKE):
            r = np.zeros(width, dtype=np.float32)
            r[dim] = sign * value
            rows.append(r)
        rows += [np.zeros(width, dtype=np.float32) for _ in range(PAUSE)]
    a = np.stack(rows)
    a[:, 6] = -1.0
    if width == 12:
        a[:, 11] = -1.0
    return a


def write_leaf(d: str, mats, gopen, *, commands=None, metadata=None) -> str:
    os.makedirs(os.path.join(d, CAM), exist_ok=True)
    open(os.path.join(d, CAM, "video.mp4"), "wb").close()
    fx._write_pose(d, np.asarray(mats), np.asarray(gopen))
    if commands is not None:
        np.savez(os.path.join(d, "physical_state.npz"), action=np.asarray(commands, dtype=np.float32))
    if metadata is not None:
        with open(os.path.join(d, "metadata.json"), "w") as f:
            json.dump(metadata, f)
    return d


def make_unit(root: str, rollout: str = "expert", *, commands=True, metadata=None, calib_commands=True) -> str:
    """``<root>/Task/episode_0/camera_poses_0/{<rollout>, calibration}``; returns the rollout leaf."""
    unit = os.path.join(root, "Task", "episode_0", "camera_poses_0")
    leaf = write_leaf(os.path.join(unit, rollout), *fx.episode_poses(T_EP),
                      commands=episode_command_rows(T_EP) if commands else None, metadata=metadata)
    if calib_commands:
        mats = np.tile(np.eye(4, dtype=np.float32), (T_CAL, 1, 1))
        mats[:, 0, 3] = np.linspace(0.0, 0.05, T_CAL)
        write_leaf(os.path.join(unit, "calibration"), mats, np.ones(T_CAL), commands=calibration_command_rows())
    else:
        write_leaf(os.path.join(unit, "calibration"), *fx.calibration_poses())
    return leaf


REAL_VIDEO_FRAMES = pea.video_frames  # the tests below replace it; one test checks the real decoder


def clip_frames(d: str) -> int:
    """Frame count of a calibration clip's (noise) videos: one per command row when it ships commands."""
    return T_CAL if os.path.isfile(os.path.join(d, "physical_state.npz")) else fx.T_CAL


@pytest.fixture(autouse=True)
def frame_counts(monkeypatch):
    monkeypatch.setattr(pea, "video_frames", clip_frames)


class Videos:
    def __call__(self, path: str) -> np.ndarray:
        d = os.path.dirname(os.path.dirname(path))
        T = clip_frames(d) if os.path.basename(d) == "calibration" else T_EP
        rng = np.random.default_rng(len(path))
        return rng.integers(0, 256, size=(T, 48, 48, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def ev():
    return load_eval_module()


@pytest.fixture
def videos(ev, monkeypatch):
    monkeypatch.setattr(GripperheadFDMDataset, "_read_video", staticmethod(Videos()))
    monkeypatch.setattr(ev, "tokenize_caption", lambda caption, tok, is_video=False, use_system_prompt=False: [1])


@pytest.mark.L0
def test_a_leaf_without_commands_gets_pose_derived_pseudo_commands(tmp_path) -> None:
    leaf = make_unit(str(tmp_path), commands=False)
    rows, source = pea.episode_rows(leaf)
    acts = eval_actions.EvalActions(rows, source)
    mats, gopen = pea.load_pose(leaf)
    steps = command_actions.pose_fallback_steps(mats.astype(np.float64), gopen.astype(np.float64))
    assert source == "pseudo_command" and rows.shape == (T_EP, 7) and rows[0, 6] == gopen[0]
    for frames in FRAMES:
        want = command_actions.action7_for_frames(steps, frames, "expert", initial_open=float(gopen[0]))
        np.testing.assert_allclose(acts.item(frames), want, rtol=0, atol=1e-9)


@pytest.mark.L0
@pytest.mark.parametrize("rollout,metadata,kind", [
    ("expert", {"episode_type": "expert_replay"}, "expert"),
    ("expert", None, "expert"),
    ("counterfactual_3", None, "counterfactual"),
    ("expert", {"episode_type": "counterfactual"}, "counterfactual"),
])
def test_native_commands_align_by_rollout_kind(tmp_path, rollout, metadata, kind) -> None:
    leaf = make_unit(str(tmp_path), rollout, metadata=metadata)
    rows, source = pea.episode_rows(leaf)
    acts = eval_actions.EvalActions(rows, source)
    _, gopen = pea.load_pose(leaf)
    steps = command_actions.command_steps(episode_command_rows(T_EP), None, strict=True,
                                          initial_open=float(gopen[0]))
    assert source == "command"
    for frames in FRAMES:
        want = command_actions.action7_for_frames(steps, frames, kind, initial_open=float(gopen[0]))
        np.testing.assert_allclose(acts.item(frames), want, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(acts.item(frames)[:, 6], want[:, 6])


@pytest.mark.L0
def test_strided_rollouts_and_row_mismatches_are_refused(tmp_path) -> None:
    leaf = make_unit(str(tmp_path / "a"), metadata={"stride": 2})
    with pytest.raises(ValueError, match="stride"):
        pea.episode_rows(leaf)
    leaf = make_unit(str(tmp_path / "b"))
    np.savez(os.path.join(leaf, "physical_state.npz"), action=episode_command_rows(T_EP - 3))
    with pytest.raises(ValueError):
        pea.episode_rows(leaf)


@pytest.mark.L0
def test_calibration_with_commands_is_cut_into_its_strokes(tmp_path) -> None:
    leaf = make_unit(str(tmp_path))
    rows, source, slots = pea.calibration_rows(os.path.join(os.path.dirname(leaf), "calibration"), 5, 12, 3)
    raw = calibration_command_rows()
    steps = command_actions.command_steps(raw, None, strict=True, initial_open=1.0)
    assert source == "command" and slots == command_actions.calib_command_segments(raw, 5)
    acts = eval_actions.EvalActions(rows, source, np.asarray(slots))
    moved = set()
    for seg in slots:
        want = command_actions.action7_for_frames(steps, seg, "calibration", initial_open=1.0)
        got = acts.item(seg)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)
        total = got[:, :6].sum(0)
        (dim,) = np.flatnonzero(np.abs(total) > 1e-4)
        moved.add((int(dim), int(np.sign(total[dim]))))
    assert moved == {(d, s) for d in range(6) for s in (1, -1)}   # both directions of all six DoF


@pytest.mark.L0
@pytest.mark.parametrize("interval,segments", [(1, 12), (3, 12), (1, 6)])
def test_calibration_without_commands_is_segmented_by_its_poses(tmp_path, interval, segments) -> None:
    leaf = make_unit(str(tmp_path), commands=False, calib_commands=False)
    calib_dir = os.path.join(os.path.dirname(leaf), "calibration")
    with open(os.path.join(calib_dir, "move_range.pkl"), "wb") as f:
        pickle.dump({"movement_order": ["X+", "Y-", "Z+", "Yaw-", "Pitch+", "Roll+"]}, f)
    rows, source, slots = pea.calibration_rows(calib_dir, 5, segments, interval)
    mats, gopen = pea.load_pose(calib_dir)
    sub = list(range(0, len(mats), interval))
    want = build_calib_segment_indices(mats[sub], 5, segments == 6, ["X+", "Y-", "Z+", "Yaw-", "Pitch+", "Roll+"],
                                       positive_body_actions=False)
    assert source == "pseudo_command" and slots == [[sub[i] for i in seg] for seg in want]
    np.testing.assert_array_equal(rows, pea.pose_rows(mats, gopen))


@pytest.mark.L0
def test_prepare_writes_every_leaf_and_keeps_existing_files(tmp_path) -> None:
    make_unit(str(tmp_path / "a"), commands=False, calib_commands=False)
    make_unit(str(tmp_path / "b"))
    root = str(tmp_path)
    assert pea.prepare(root) == {"calibration/command": 1, "calibration/pseudo_command": 1,
                                 "episode/command": 1, "episode/pseudo_command": 1}
    assert pea.prepare(root) == {"kept": 4}
    assert sum(pea.prepare(root, overwrite=True).values()) == 4
    calib = eval_actions.read(os.path.join(root, "b", "Task", "episode_0", "camera_poses_0", "calibration"))
    assert calib.calib_frames.shape == (12, 5) and len(calib) == T_CAL


@pytest.mark.L0
def test_prepare_lists_the_directories_it_cannot_convert(tmp_path, capsys) -> None:
    leaf = make_unit(str(tmp_path / "a"), metadata={"stride": 2})
    make_unit(str(tmp_path / "b"), commands=False)
    counts = pea.prepare(str(tmp_path))
    assert list(counts.pop("errors")) == [leaf] and sum(counts.values()) == 3
    assert not os.path.exists(os.path.join(leaf, eval_actions.FILE_NAME))
    with pytest.raises(SystemExit, match="for 1 of 4 directories"):
        pea.main(["--eval-set", str(tmp_path), "--overwrite"])
    assert "stride" in capsys.readouterr().err


@pytest.mark.L0
def test_the_evaluation_feeds_the_prepared_actions(ev, tmp_path, videos, monkeypatch) -> None:
    make_unit(str(tmp_path / "data"))
    pea.prepare(str(tmp_path / "data"))
    model = run_main(ev, monkeypatch, str(tmp_path / "data"), tmp_path / "out")
    leaf = ev.discover_leaves(str(tmp_path / "data"))[0]
    acts = eval_actions.read(leaf)
    calib = eval_actions.read(os.path.join(os.path.dirname(leaf), "calibration"))
    for (batch, _), start in zip(model.calls, (0, 16, 32)):
        cf = [min(start + j, T_EP - 1) for j in range(17)]
        assert torch.equal(batch["action"][0][-1][:, :7], torch.from_numpy(acts.item(cf)))
        for a, seg in zip(batch["action"][0][:12], calib.calib_frames):
            assert torch.equal(a[:, :7], torch.from_numpy(calib.item(seg)))
    summary = json.loads((tmp_path / "out" / "t" / CAM / "summary.json").read_text())
    assert summary["action_sources"] == {"command": 1} and summary["calib_sources"] == {"command": 1}


@pytest.mark.L0
def test_mismatched_calibration_slots_are_refused(ev, tmp_path, videos, monkeypatch) -> None:
    make_unit(str(tmp_path / "data"))
    pea.prepare(str(tmp_path / "data"), segments=6)
    with pytest.raises(SystemExit):                                   # the only episode is skipped
        run_main(ev, monkeypatch, str(tmp_path / "data"), tmp_path / "out")
    skipped = json.loads((tmp_path / "out" / "t" / CAM / "_skipped_rank0.json").read_text())
    assert "calib-segments" in next(iter(skipped.values()))


def write_mp4(path: str, n: int) -> None:
    import imageio

    os.makedirs(os.path.dirname(path), exist_ok=True)
    imageio.mimwrite(path, [np.full((32, 32, 3), (9 * i) % 255, dtype=np.uint8) for i in range(n)], fps=15,
                     macro_block_size=1)


@pytest.mark.L0
def test_video_frames_decodes_every_camera_and_refuses_unequal_lengths(tmp_path) -> None:
    clip = tmp_path / "calibration"
    write_mp4(str(clip / "left_rgb" / "video.mp4"), 23)
    write_mp4(str(clip / "side_rgb" / "video.mp4"), 23)
    assert REAL_VIDEO_FRAMES(str(clip)) == 23
    write_mp4(str(clip / "side_rgb" / "video.mp4"), 21)
    with pytest.raises(ValueError, match="differ in length"):
        REAL_VIDEO_FRAMES(str(clip))
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        REAL_VIDEO_FRAMES(str(tmp_path / "empty"))


@pytest.mark.L0
def test_prepare_lists_unreadable_files_and_keeps_walking(tmp_path) -> None:
    bad = make_unit(str(tmp_path / "a"))
    with open(os.path.join(bad, "physical_state.npz"), "wb") as f:
        f.write(b"not a zip")
    make_unit(str(tmp_path / "b"), commands=False)
    counts = pea.prepare(str(tmp_path))
    assert list(counts.pop("errors")) == [bad] and sum(counts.values()) == 3
