# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``action_source="command"`` through the dataset, on a synthetic sim unit with the shipped strip recipe.

The unit mimics a robosuite export: ``expert`` (a state replay, ``episode_type=expert_replay``), a scripted
counterfactual whose commands equal the expert's (``scripted_diverge`` + breakpoint), and a ``calibration`` clip of
12 single-dimension command strokes; every rollout has three cameras (two third-person + wrist), ``pose.pkl`` and
``physical_state.npz``. Videos are deterministic noise (``_read_video`` is patched), poses integrate the commands.
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import zlib

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from cosmos_framework.data.vfm.action import command_actions as ca
from cosmos_framework.data.vfm.action.calib_segments import build_calib_segment_indices
from cosmos_framework.data.vfm.action.datasets.gripperhead_fdm_dataset import (
    GripperheadFDMDataset,
    get_gripperhead_fdm_sft_dataset,
)

CAMS = ("agentview_rgb", "agentview_rgb_1", "wrist_rgb")
T_EP = 90
BP = 60  # scripted counterfactual breakpoint (saved-frame index)


def _episode_rows(T: int = T_EP) -> np.ndarray:
    rng = np.random.default_rng(0)
    rows = np.zeros((T, 7), np.float32)
    rows[:, :6] = rng.uniform(-0.3, 0.3, size=(T, 6))
    rows[:, 6] = np.where((np.arange(T) // 20) % 2 == 0, -1.0, 1.0)  # open / close blocks
    rows[30:35, 6] = 0.0  # holds carry the last state
    return rows


def _calib_rows(n_pos: int = 6, n_rot: int = 6, pause: int = 3) -> np.ndarray:
    rows = []
    for d in (2, 0, 1, 4, 5, 3):  # out and back per DoF, like a real calibration clip
        n, v = (n_pos, 0.4) if d < 3 else (n_rot, 0.3)
        for sgn in (1.0, -1.0):
            r = np.zeros(7, np.float32)
            r[d] = sgn * v
            rows += [r] * n + [np.zeros(7, np.float32)] * pause
    a = np.stack(rows)
    a[:, 6] = -1.0
    return a


def _integrate(rows: np.ndarray, after: bool) -> np.ndarray:
    """Base-frame poses driven by the OSC commands: frame t is the state before (expert) / after (rollout) row t."""
    T = len(rows)
    mats = np.tile(np.eye(4), (T, 1, 1))
    cur = np.eye(4)
    cur[:3, 3] = [0.5, 0.0, 0.3]
    for t in range(T):
        if not after:
            mats[t] = cur
        nxt = cur.copy()
        nxt[:3, 3] += np.clip(rows[t, :3], -1, 1) * 0.05
        nxt[:3, :3] = Rotation.from_rotvec(np.clip(rows[t, 3:6], -1, 1) * 0.5).as_matrix() @ cur[:3, :3]
        cur = nxt
        if after:
            mats[t] = cur
    return mats


def _write_rollout(d: str, rows: np.ndarray, after: bool, metadata: dict | None, physical_state: bool = True) -> None:
    for c in CAMS:
        os.makedirs(os.path.join(d, c), exist_ok=True)
        open(os.path.join(d, c, "video.mp4"), "wb").close()
    gopen = ca.gripper_command_to_open(rows[:, 6])
    with open(os.path.join(d, "pose.pkl"), "wb") as f:
        pickle.dump({"gripper_matrix": _integrate(rows, after).astype(np.float32), "gripper_open": gopen}, f)
    if physical_state:
        registry = json.dumps({"robot": {"action_split_indexes": {"right": [0, 6], "right_gripper": [6, 7]}}})
        np.savez(os.path.join(d, "physical_state.npz"), action=rows,
                 registry_json=np.frombuffer(registry.encode(), dtype=np.uint8))
    if metadata is not None:
        with open(os.path.join(d, "metadata.json"), "w") as f:
            json.dump(metadata, f)


def make_unit(root: str, physical_state: bool = True) -> str:
    unit = os.path.join(root, "StackBlocks", "episode_0", "camera_poses_0")
    rows = _episode_rows()
    _write_rollout(os.path.join(unit, "expert"), rows, False, {"episode_type": "expert_replay", "stride": 1},
                   physical_state)
    cf = {"episode_type": "counterfactual", "counterfactual_mode": "scripted_diverge", "breakpoint_step": BP + 2,
          "record_start_step": 2, "stride": 1}
    _write_rollout(os.path.join(unit, "counterfactual_000"), rows, True, cf, physical_state)
    _write_rollout(os.path.join(unit, "calibration"), _calib_rows(), True, None, physical_state)
    return unit


class NoiseVideos:
    """``_read_video`` stand-in: (T, 48, 64, 3) noise seeded by path; T = the rollout's pose count."""

    def __call__(self, path: str) -> np.ndarray:
        with open(os.path.join(os.path.dirname(os.path.dirname(path)), "pose.pkl"), "rb") as f:
            T = len(pickle.load(f)["gripper_matrix"])
        rng = np.random.default_rng(zlib.crc32(path.encode()))
        return rng.integers(0, 256, size=(T, 48, 64, 3), dtype=np.uint8)


@pytest.fixture(autouse=True)
def noise(monkeypatch):
    monkeypatch.setattr(GripperheadFDMDataset, "_read_video", staticmethod(NoiseVideos()))


def recipe_dataset(root: str, tmp_path, **kw) -> GripperheadFDMDataset:
    """The shipped recipe (dataset defaults), deterministic where a test needs it."""
    base = dict(dataset_multiplier=1, seed=0, episodes_cache_path=str(tmp_path / "eps.json"), p_null_action=0.0,
                future_min_frames=16)
    base.update(kw)
    return GripperheadFDMDataset(roots=[root], **base)


def load_at(ds: GripperheadFDMDataset, leaf: str, anchor: int, monkeypatch) -> dict:
    epi = next(e for e in ds.episodes if e["path"] == leaf)
    mats, gopen, rgb, total = ds._raw_load(leaf)
    monkeypatch.setattr(ds, "_sample_anchor", lambda *_: int(anchor))
    ds._sample_photometric()
    ds._sample_multiview_plan(leaf)
    try:
        return ds._load_sample_multiitem(leaf, epi, mats, gopen, rgb, total, "forward_dynamics")
    finally:
        ds._mv_frames = None


def _steps(leaf: str) -> ca.CommandSteps:
    with np.load(os.path.join(leaf, "physical_state.npz")) as z:
        rows = np.asarray(z["action"])
    with open(os.path.join(leaf, "pose.pkl"), "rb") as f:
        g0 = float(np.asarray(pickle.load(f)["gripper_open"])[0] > 0.6)
    return ca.command_steps(rows, initial_open=g0)


# ------------------------------------------------------------------ recipe sample
@pytest.mark.L0
def test_strip_recipe_command_sample(tmp_path, monkeypatch) -> None:
    """Shipped recipe: 12 calibration items + history + current+future, each a 1536x384 strip canvas; every action
    block is the rollout's commands (current+future == A[1..16]); the calibration slots are the command strokes."""
    unit = make_unit(str(tmp_path / "data"))
    ds = recipe_dataset(str(tmp_path / "data"), tmp_path, p_pose_axis_aug=0.0, p_include_calibration=1.0)
    assert ds.action_source == "command" and ds.multiview_layout == "strip" and ds.viewpoint == "concat_view"
    for rollout, kind in (("expert", "expert"), ("counterfactual_000", "counterfactual")):
        leaf = os.path.join(unit, rollout)
        assert ds._command_rollout_kind(leaf) == kind
        steps = _steps(leaf)
        t0 = 40 if kind == "expert" else 20
        out = load_at(ds, leaf, t0, monkeypatch)
        assert [tuple(v.shape) for v in out["video"]] == [(3, 5, 384, 1536)] * 12 + [(3, 25, 384, 1536),
                                                                                       (3, 17, 384, 1536)]
        assert all(v.dtype == torch.uint8 for v in out["video"])
        acts = [a.numpy() for a in out["action"]]
        assert [a.shape for a in acts] == [(4, 7)] * 12 + [(24, 7), (16, 7)]
        np.testing.assert_array_equal(acts[-1], steps.action7[ca.future_action_indices(t0, 16, kind)])
        np.testing.assert_array_equal(out["initial_pose"].numpy(), ds._raw_load(leaf)[0][t0])
    cdir = os.path.join(unit, "calibration")
    with np.load(os.path.join(cdir, "physical_state.npz")) as z:
        cal = np.asarray(z["action"])
    csteps = _steps(cdir)
    want = [ca.action7_for_frames(csteps, fr, "calibration", initial_open=1.0) for fr in ca.calib_command_segments(cal)]
    for k in range(12):
        np.testing.assert_array_equal(acts[k], want[k])
    assert dict(ds._action_source_counts) == {"sim": 2, "calib_command": 2}


@pytest.mark.L0
def test_expert_window_at_t0_plus_1_equals_counterfactual_at_t0(tmp_path, monkeypatch) -> None:
    """Alignment through the dataset: the expert replay records frame t BEFORE command t, an action rollout AFTER
    it, so with the same commands the expert window anchored at t0+1 and the rollout window at t0 carry identical
    actions (history and current+future)."""
    unit = make_unit(str(tmp_path / "data"))
    ds = recipe_dataset(str(tmp_path / "data"), tmp_path, use_calibration=False, cf_breakpoint_anchor=False,
                        p_pose_axis_aug=0.0)
    for t0 in (30, 45, 60):
        ds.rng.seed(7)
        a = load_at(ds, os.path.join(unit, "expert"), t0 + 1, monkeypatch)
        ds.rng.seed(7)
        b = load_at(ds, os.path.join(unit, "counterfactual_000"), t0, monkeypatch)
        torch.testing.assert_close(a["action"][-1], b["action"][-1], rtol=0, atol=0)
        torch.testing.assert_close(a["action"][0], b["action"][0], rtol=0, atol=0)


def _rot(e_deg) -> np.ndarray:
    return Rotation.from_euler("xyz", np.asarray(e_deg, np.float64), degrees=True).as_matrix()


@pytest.mark.L0
def test_axis_aug_conjugates_every_command_item_identically(tmp_path, monkeypatch) -> None:
    """One (S, s) per sample relabels calibration, history and current+future alike, as the conjugation
    t' = s S^T t, R' = S^T R S of the commands (the pose relabel R @ S would be a no-op on base-frame deltas)."""
    unit = make_unit(str(tmp_path / "data"))
    leaf = os.path.join(unit, "counterfactual_000")
    S = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], np.float32)  # a signed permutation, det +1
    s = 1.3
    plain = recipe_dataset(str(tmp_path / "data"), tmp_path, p_include_calibration=1.0, cf_breakpoint_anchor=False)
    aug = recipe_dataset(str(tmp_path / "data"), tmp_path, p_include_calibration=1.0, cf_breakpoint_anchor=False)
    plain._sample_axis_st = lambda: None
    aug._sample_axis_st = lambda: (S, s)
    a = load_at(plain, leaf, 50, monkeypatch)
    b = load_at(aug, leaf, 50, monkeypatch)
    assert len(a["action"]) == len(b["action"]) == 14
    moved = 0
    for pa, pb in zip(a["action"], b["action"]):
        pa, pb = pa.numpy().astype(np.float64), pb.numpy().astype(np.float64)
        np.testing.assert_allclose(pb[:, :3], s * pa[:, :3] @ S, atol=1e-4)
        for ra, rb in zip(pa[:, 3:6], pb[:, 3:6]):
            np.testing.assert_allclose(_rot(rb), S.T @ _rot(ra) @ S, atol=1e-5)
        np.testing.assert_array_equal(pa[:, 6], pb[:, 6])
        moved += int(not np.allclose(pa[:, :6], pb[:, :6]))
    assert moved >= 12
    torch.testing.assert_close(a["initial_pose"], b["initial_pose"])  # the poses stay raw


# ------------------------------------------------------------------ pose-derived pseudo-commands
@pytest.mark.L0
def test_leaves_without_physical_state_use_pose_derived_pseudo_commands(tmp_path, monkeypatch) -> None:
    """No commands anywhere: the episode and its calibration both use the pose-derived pseudo-commands (expert
    alignment), the calibration keeps the world-pose segmentation of the pose path."""
    unit = make_unit(str(tmp_path / "data"), physical_state=False)
    ds = recipe_dataset(str(tmp_path / "data"), tmp_path, p_pose_axis_aug=0.0, p_include_calibration=1.0)
    leaf = os.path.join(unit, "expert")
    mats, gopen, _, _ = ds._raw_load(leaf)
    out = load_at(ds, leaf, 40, monkeypatch)
    assert dict(ds._action_source_counts) == {"fallback": 1, "calib_fallback": 1}
    steps = ca.pose_fallback_steps(mats, gopen)
    np.testing.assert_array_equal(out["action"][-1].numpy(), ca.action7_for_frames(
        steps, range(40, 57), "expert", initial_open=float(gopen[0])))
    cdir = os.path.join(unit, "calibration")
    cmats, copen, crgb, _ = ds._raw_load(cdir)
    sub = list(range(0, min(len(cmats), len(crgb)), 3))
    csteps = ca.pose_fallback_steps(cmats, copen)
    segs = build_calib_segment_indices(cmats[sub], 5, False, None)
    assert len(segs) == 12
    for k, seg in enumerate(segs):
        np.testing.assert_array_equal(out["action"][k].numpy(), ca.action7_for_frames(
            csteps, [sub[i] for i in seg], "expert", initial_open=float(copen[0])))
    assert float(out["action"][-1][:, :3].abs().max()) <= 5.0 + 1e-5  # clipped to the command range


@pytest.mark.L0
def test_command_calibration_needs_twelve_strokes(tmp_path, monkeypatch) -> None:
    """A calibration clip whose commands are not 12 single-dimension strokes falls back to the null calibration."""
    unit = make_unit(str(tmp_path / "data"))
    cdir = os.path.join(unit, "calibration")
    rows = _calib_rows()[:-9]  # drop the last stroke
    np.savez(os.path.join(cdir, "physical_state.npz"), action=rows)
    with open(os.path.join(cdir, "pose.pkl"), "wb") as f:
        pickle.dump({"gripper_matrix": _integrate(rows, True).astype(np.float32),
                     "gripper_open": np.ones(len(rows), np.float32)}, f)
    ds = recipe_dataset(str(tmp_path / "data"), tmp_path, p_include_calibration=1.0)
    out = load_at(ds, os.path.join(unit, "expert"), 40, monkeypatch)
    assert all(int(v.max()) == 0 for v in out["video"][:12])
    assert all(float(a.abs().max()) == 0.0 for a in out["action"][:12])


# ------------------------------------------------------------------ guards / metadata
@pytest.mark.L0
def test_action_source_command_guards(tmp_path) -> None:
    root = str(tmp_path / "data")
    make_unit(root)
    for over, match in [
        (dict(action_rotation_format="rot6d"), "euler_xyz"),
        (dict(action_translation_scale=1.0), "100 / 57.2958"),
        (dict(action_rotation_scale=1.0), "100 / 57.2958"),
        (dict(action_pose_convention="backward_anchored"), "backward_framewise"),
        (dict(calib_num_segments=6, calib_positive_body_actions=True), "calib_positive_body_actions"),
    ]:
        with pytest.raises(ValueError, match=match):
            recipe_dataset(root, tmp_path, **over)
        assert recipe_dataset(root, tmp_path, action_source="pose", **over).action_source == "pose"
    with pytest.raises(ValueError, match="action_source"):
        recipe_dataset(root, tmp_path, action_source="commands")


@pytest.mark.L0
def test_strided_rollouts_are_skipped_in_command_mode(tmp_path) -> None:
    unit = make_unit(str(tmp_path / "data"))
    leaf = os.path.join(unit, "expert")
    with open(os.path.join(leaf, "metadata.json"), "w") as f:
        json.dump({"episode_type": "expert_replay", "stride": 2}, f)
    ds = recipe_dataset(str(tmp_path / "data"), tmp_path)
    mats, gopen, _, total = ds._raw_load(leaf)
    with pytest.raises(ValueError, match="stride"):
        ds._load_commands(leaf, total, gopen)


@pytest.mark.L0
def test_cf_breakpoint_anchor_pins_scripted_counterfactuals(tmp_path) -> None:
    unit = make_unit(str(tmp_path / "data"))
    cf, ex = os.path.join(unit, "counterfactual_000"), os.path.join(unit, "expert")
    ds = recipe_dataset(str(tmp_path / "data"), tmp_path)
    state = ds.rng.getstate()
    assert ds._sample_anchor(cf, T_EP, "forward_dynamics") == BP  # breakpoint_step - record_start_step
    assert ds.rng.getstate() == state  # the pin draws nothing
    assert ds._counterfactual_breakpoint(ex) is None
    off = recipe_dataset(str(tmp_path / "data"), tmp_path, cf_breakpoint_anchor=False)
    assert {off._sample_anchor(cf, T_EP, "forward_dynamics") for _ in range(20)} != {BP}


@pytest.mark.L0
def test_command_single_item_path(tmp_path) -> None:
    """num_history_frames=1 without calibration: one current+future clip whose action is A[1..16]."""
    unit = make_unit(str(tmp_path / "data"))
    shutil.rmtree(os.path.join(unit, "counterfactual_000"))
    ds = recipe_dataset(str(tmp_path / "data"), tmp_path, num_history_frames=1, use_calibration=False,
                        p_pose_axis_aug=0.0, contact_bias_prob=0.0)
    leaf = os.path.join(unit, "expert")
    steps, mats = _steps(leaf), ds._raw_load(leaf)[0]
    for i in range(4):
        out = ds[i]
        assert out["action"].shape == (16, 7) and tuple(out["video"].shape) == (3, 17, 384, 1536)
        (t0,) = np.flatnonzero(np.all(mats == out["initial_pose"].numpy(), axis=(1, 2)))
        np.testing.assert_array_equal(out["action"].numpy(), steps.action7[ca.future_action_indices(t0, 16, "expert")])


@pytest.mark.L0
def test_factory_defaults_build_the_recipe(tmp_path) -> None:
    root = str(tmp_path / "data")
    make_unit(root)
    ds = get_gripperhead_fdm_sft_dataset(roots=[root], episodes_cache_path=str(tmp_path / "c.json"),
                                         dataset_multiplier=1, tokenizer_config=None)
    inner = ds._dataset
    assert ds._resolution == "mv_strip3_512_4x3"
    assert (inner.action_source, inner.calib_num_segments, inner.calib_positive_body_actions) == ("command", 12, False)
    assert (inner.p_include_history, inner.p_pose_axis_aug, inner.photometric_aug_enabled) == (0.75, 0.9, True)
    assert inner.include_perturb and inner.include_counterfactual and inner.cf_breakpoint_anchor
    assert (inner.multiview_p_drop1, inner.multiview_p_drop2, inner.p_mask_history) == (0.1, 0.05, 0.0)
    sample = ds._dataset[0]
    assert len(sample["video"]) == 14 and sample["action"][-1].shape == (16, 7)
