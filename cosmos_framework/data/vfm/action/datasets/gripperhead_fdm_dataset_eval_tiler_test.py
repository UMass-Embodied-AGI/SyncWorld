# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``GripperheadFDMDataset.multiview_eval_tiler`` -- the composition-only tiler an evaluation script uses.

Its canvases must be byte-equal to ``GripperheadFDMDataset(is_train=False)`` items, episode AND calibration, for
every layout x cell aspect, square and 16:9 sources; tiling a whole episode once and slicing must equal tiling each
item; and the eval plan must draw no randomness. Videos are deterministic NOISE seeded by path, so a crop that is
off by one pixel, another resampling, or a different camera in a slot all fail.
"""

from __future__ import annotations

import os
import pickle
import zlib

import numpy as np
import pytest
import torch

from cosmos_framework.data.vfm.action import multiview_eval as mve
from cosmos_framework.data.vfm.action import view_tiling as vt
from cosmos_framework.data.vfm.action.datasets.gripperhead_fdm_dataset import (
    GripperheadFDMDataset,
    get_gripperhead_fdm_sft_dataset,
)

CAMS = ("agentview_rgb", "agentview_rgb_1", "wrist_rgb")
CALIB_STEPS = 4  # frames per one-sign sweep of one DoF
T_EP, T_CAL = 40, 2 + 12 * CALIB_STEPS  # calibration: rest, 6 DoF x (+, -) sweeps, rest
H_HIST, P_PRED, S_HIST = 9, 8, 2
SOURCES = {"square": (48, 48), "wide": (36, 64)}  # (H, W) of every camera: 1:1 and 16:9
# The shipped recipe's TRAINING-only multiview knobs: all must be inert at is_train=False.
TRAIN_KNOBS = dict(
    multiview_shuffle="third_person", multiview_p_drop1=0.1, multiview_p_drop2=0.05, multiview_random_crop_y=True
)


class NoiseVideos:
    """Stand-in for ``_read_video``: path -> (T, H, W, 3) uint8 noise, deterministic per path."""

    def __init__(self, hw=(48, 48), hw_by_cam=None, length_by_cam=None):
        self.hw = hw
        self.hw_by_cam = dict(hw_by_cam or {})
        self.length_by_cam = dict(length_by_cam or {})

    def __call__(self, path: str) -> np.ndarray:
        cam = os.path.basename(os.path.dirname(path))
        sub = os.path.basename(os.path.dirname(os.path.dirname(path)))
        T = self.length_by_cam.get(cam, T_CAL if sub == "calibration" else T_EP)
        H, W = self.hw_by_cam.get(cam, self.hw)
        rng = np.random.default_rng(zlib.crc32(path.encode()))
        return rng.integers(0, 256, size=(T, H, W, 3), dtype=np.uint8)


def _rot(axis: int, deg: float) -> np.ndarray:
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def _write_pose(d: str, mats: np.ndarray, gopen: np.ndarray) -> None:
    with open(os.path.join(d, "pose.pkl"), "wb") as f:
        pickle.dump({"gripper_matrix": mats.astype(np.float32), "gripper_open": gopen.astype(np.float32)}, f)


def episode_poses(T: int = T_EP) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, T)
    mats = np.tile(np.eye(4), (T, 1, 1))
    mats[:, 0, 3] = 0.2 * t
    mats[:, 1, 3] = 0.05 * np.sin(6 * t)
    mats[:, 2, 3] = 0.03 * t * t
    for k in range(T):
        mats[k, :3, :3] = _rot(2, 40 * t[k]) @ _rot(1, 10 * np.sin(4 * t[k]))
    return mats, (np.arange(T) % 20 < 10).astype(np.float32)


def calibration_poses() -> tuple[np.ndarray, np.ndarray]:
    """Sweep each DoF + then - (12 monotone runs), like a real calibration clip."""
    mats = [np.eye(4)]
    for dof in range(6):
        for sign in (1.0, -1.0):
            for _ in range(CALIB_STEPS):
                m = mats[-1].copy()
                if dof < 3:
                    m[dof, 3] += sign * 0.01
                else:
                    m[:3, :3] = m[:3, :3] @ _rot(dof - 3, sign * 3.0)
                mats.append(m)
    mats.append(mats[-1].copy())
    mats = np.stack(mats)
    assert len(mats) == T_CAL
    return mats, np.ones(T_CAL, dtype=np.float32)


def make_tree(root: str, cams=CAMS, calib_cams=CAMS, n_eps: int = 1) -> str:
    for e in range(n_eps):
        unit = os.path.join(root, "RubiksCube", f"episode_{e}", "camera_poses_0")
        for sub, cs, poses in (("expert", cams, episode_poses()), ("calibration", calib_cams, calibration_poses())):
            d = os.path.join(unit, sub)
            for c in cs:
                os.makedirs(os.path.join(d, c), exist_ok=True)
                open(os.path.join(d, c, "video.mp4"), "wb").close()
            _write_pose(d, *poses)
    return root


def eval_dataset(root: str, tmp_path, layout: str, cell: int, aspect: str, **kw) -> GripperheadFDMDataset:
    """An is_train=False dataset with the shipped multiview recipe (12 calib segments, euler cm/deg, ...)."""
    base = dict(
        is_train=False,
        num_history_frames=H_HIST,
        num_pred_frames=P_PRED,
        history_frame_stride=S_HIST,
        use_calibration=True,
        calib_num_segments=12,
        calib_seg_len=5,
        calib_frame_interval=1,
        multiview_layout=layout,
        multiview_cell_size=cell,
        multiview_cell_aspect=aspect,
        multiview_wrist_crop_y=1.0,
        multiview_max_third_person=2,
        action_rotation_format="euler_xyz",
        action_translation_scale=100.0,
        action_rotation_scale=57.2958,
        action_pose_convention="backward_framewise",
        p_null_action=0.0,
        contact_bias_prob=0.0,
        dataset_multiplier=1,
        seed=0,
        episodes_cache_path=str(tmp_path / "eps_cache.json"),
        **TRAIN_KNOBS,
    )
    base.update(kw)
    return GripperheadFDMDataset(roots=[root], **base)


def record_eval_sample(ds: GripperheadFDMDataset, monkeypatch, anchor: int):
    """``ds._load_sample(0)`` with the anchor pinned, recording every ``_frames_to_item(main, idx, leaf=d)``
    call as ``(d, idx, output)`` (calibration items first, then the current+future item, then the history)."""
    calls = []
    orig = GripperheadFDMDataset._frames_to_item

    def spy(self, main_frames, indices, *, leaf=None):
        out = orig(self, main_frames, indices, leaf=leaf)
        calls.append((leaf, [int(i) for i in indices], out))
        return out

    monkeypatch.setattr(GripperheadFDMDataset, "_sample_anchor", lambda self, leaf, total, mode: int(anchor))
    monkeypatch.setattr(GripperheadFDMDataset, "_frames_to_item", spy)
    try:
        sample = ds._load_sample(0)
    finally:
        monkeypatch.setattr(GripperheadFDMDataset, "_frames_to_item", orig)
    return sample, calls


@pytest.fixture
def noise(monkeypatch):
    def install(hw=(48, 48), **kw):
        fv = NoiseVideos(hw, **kw)
        monkeypatch.setattr(GripperheadFDMDataset, "_read_video", staticmethod(fv))
        return fv

    return install


# ------------------------------------------------------------------ byte equality with the eval dataset
@pytest.mark.L0
@pytest.mark.parametrize("source", sorted(SOURCES))
@pytest.mark.parametrize("aspect", ["square", "4x3"])
@pytest.mark.parametrize("layout", ["strip", "grid", "hero", "hero_wrist"])
def test_eval_tiler_reproduces_eval_dataset_items(tmp_path, monkeypatch, noise, layout, aspect, source) -> None:
    noise(SOURCES[source])
    root = make_tree(str(tmp_path / "data"))
    ds = eval_dataset(root, tmp_path, layout, 32, aspect)
    leaf = ds.episodes[0]["path"]
    sample, calls = record_eval_sample(ds, monkeypatch, anchor=7)  # 7 // 2 = 3 real history frames + padding
    assert len(calls) == 12 + 2 and len(sample["video"]) == 12 + 2
    calib_dir = ds._resolve_calib_dir(leaf)
    assert [d for d, _, _ in calls] == [calib_dir] * 12 + [leaf, leaf]

    tiler = GripperheadFDMDataset.multiview_eval_tiler(
        layout=layout, cell_size=32, cell_aspect=aspect, wrist_crop_y=1.0, max_third_person=2
    )
    assert (tiler._mv_canvas_wh, tiler._mv_rects, tiler._mv_num_slots) == (
        ds._mv_canvas_wh,
        ds._mv_rects,
        ds._mv_num_slots,
    )
    plan = tiler._multiview_plan(leaf, None)
    assert plan == ds._cur_mv and not plan["dropped"] and "crop_y" not in plan
    assert [r for r in plan["slots"] if r] == ["tp0", "tp1", "wrist"]  # canonical order
    tiler._cur_mv = plan
    main = tiler._read_video(os.path.join(leaf, "agentview_rgb", "video.mp4"))
    canvas = tiler._frames_to_item(main, list(range(len(main))), leaf=leaf)  # whole episode, once
    assert canvas.dtype == torch.uint8 and canvas.shape[1:] == (T_EP, ds._mv_canvas_wh[1], ds._mv_canvas_wh[0])
    for d, idx, ref in calls:
        d_main = tiler._read_video(os.path.join(d, "agentview_rgb", "video.mp4"))
        got = tiler._frames_to_item(d_main, idx, leaf=d)
        assert torch.equal(got, ref), (d, idx)
        if d == leaf:
            assert torch.equal(canvas[:, idx], ref), idx  # slicing == per-item tiling
    # ...and those are the sample's items: [calib x 12, history, current+future]
    assert all(torch.equal(v, ref) for v, (_, _, ref) in zip(sample["video"][:12], calls[:12]))
    assert torch.equal(sample["video"][12], calls[13][2]) and torch.equal(sample["video"][13], calls[12][2])
    assert calls[13][1] == [1, 3, 5, 5, 5, 5, 5, 5, 5]  # eval-mode padded history
    tiler._mv_frames = None


@pytest.mark.L0
@pytest.mark.parametrize("chunk", [1, 7, T_EP])
def test_tiling_in_chunks_equals_tiling_at_once(tmp_path, noise, chunk) -> None:
    noise((36, 64), hw_by_cam={"wrist_rgb": (48, 48)})  # mixed source shapes in one canvas
    root = make_tree(str(tmp_path / "data"))
    tiler = GripperheadFDMDataset.multiview_eval_tiler(layout="hero_wrist", cell_size=32, cell_aspect="4x3")
    leaf = os.path.join(root, "RubiksCube", "episode_0", "camera_poses_0", "expert")
    tiler._cur_mv = tiler._multiview_plan(leaf, None)
    main = tiler._read_video(os.path.join(leaf, "agentview_rgb", "video.mp4"))
    whole = tiler._frames_to_item(main, list(range(T_EP)), leaf=leaf)
    parts = [
        tiler._frames_to_item(main, list(range(i, min(T_EP, i + chunk))), leaf=leaf)
        for i in range(0, T_EP, chunk)
    ]
    assert torch.equal(torch.cat(parts, dim=1), whole)


# ------------------------------------------------------------------ the eval plan
@pytest.mark.L0
def test_eval_plan_draws_no_randomness_and_ignores_training_knobs(tmp_path, noise) -> None:
    noise()
    root = make_tree(str(tmp_path / "data"))
    ds = eval_dataset(
        root, tmp_path, "strip", 32, "4x3", multiview_shuffle="all", multiview_p_drop1=0.5, multiview_p_drop2=0.5
    )
    leaf = ds.episodes[0]["path"]
    state = ds.rng.getstate()
    for _ in range(5):
        ds._sample_multiview_plan(leaf)
        assert ds._cur_mv == {"slots": ["tp0", "tp1", "wrist"], "dropped": frozenset()}
    assert ds.rng.getstate() == state
    tiler = GripperheadFDMDataset.multiview_eval_tiler(layout="strip", cell_size=32, cell_aspect="4x3")
    assert tiler.rng is None  # a stray draw would fail loudly
    tiler._sample_multiview_plan(leaf)
    assert tiler._cur_mv == ds._cur_mv


@pytest.mark.L0
def test_eval_tiler_crop_anchors_are_the_fixed_eval_ones(tmp_path, noise) -> None:
    """Square sources in 4:3 cells lose rows: third-person centered (0.5), wrist at ``wrist_crop_y``."""
    noise()
    root = make_tree(str(tmp_path / "data"))
    leaf = os.path.join(root, "RubiksCube", "episode_0", "camera_poses_0", "expert")
    for wrist_crop_y in (1.0, 0.25):
        tiler = GripperheadFDMDataset.multiview_eval_tiler(
            layout="strip", cell_size=48, cell_aspect="4x3", wrist_crop_y=wrist_crop_y
        )
        tiler._cur_mv = tiler._multiview_plan(leaf, None)
        main = tiler._read_video(os.path.join(leaf, "agentview_rgb", "video.mp4"))
        canvas = tiler._frames_to_item(main, [3], leaf=leaf)  # (3, 1, 36, 144)
        for (x0, y0, w, h), role, cam in zip(tiler._mv_rects, tiler._cur_mv["slots"], CAMS):
            src = tiler._read_video(os.path.join(leaf, cam, "video.mp4"))[3]  # 48x48 -> 48x36 cell: 12 rows go
            top = int(12 * (wrist_crop_y if role == "wrist" else 0.5))
            assert torch.equal(
                canvas[:, 0, y0 : y0 + h, x0 : x0 + w], torch.from_numpy(src[top : top + 36]).permute(2, 0, 1)
            )


# ------------------------------------------------------------------ geometry / construction
@pytest.mark.L0
@pytest.mark.parametrize(
    "layout,resolution,aspect,tier,canvas_wh",
    [
        ("hero", "512", "4x3", "mv_hero_256_4x3", (512, 576)),
        ("hero_wrist", "256", "4x3", "mv_hero_wrist_256_4x3", (512, 576)),
        ("strip", "256", "square", "mv_strip3_256", (768, 256)),
        ("strip", "384", "square", "mv_strip3_384", (1152, 384)),
    ],
)
def test_cell_size_zero_resolves_like_the_dataset_factory(
    tmp_path, noise, layout, resolution, aspect, tier, canvas_wh
) -> None:
    noise()
    root = make_tree(str(tmp_path / "data"))
    ds = get_gripperhead_fdm_sft_dataset(
        roots=[root],
        episodes_cache_path=str(tmp_path / "c.json"),
        num_history_frames=H_HIST,
        num_pred_frames=P_PRED,
        history_frame_stride=S_HIST,
        use_calibration="true",
        dataset_multiplier=1,
        tokenizer_config=None,
        is_train="false",
        resolution=resolution,
        multiview_layout=layout,
        multiview_cell_size="0",
        multiview_cell_aspect=aspect,
    )
    tiler = GripperheadFDMDataset.multiview_eval_tiler(
        layout=layout, cell_size=0, cell_aspect=aspect, base_resolution=resolution
    )
    inner = ds._dataset
    assert (
        ds._resolution
        == tier
        == vt.tier_key(tiler.multiview_layout, tiler._mv_cell_w, tiler.multiview_cell_aspect, tiler._mv_num_slots)
    )
    assert tiler._mv_canvas_wh == inner._mv_canvas_wh == canvas_wh
    assert tiler._mv_rects == inner._mv_rects and tiler._mv_slot_areas == inner._mv_slot_areas
    assert inner._mv_cell_w == tiler._mv_cell_w


@pytest.mark.L0
def test_eval_tiler_validates_like_the_dataset() -> None:
    with pytest.raises(ValueError, match="needs a multi-camera layout"):
        GripperheadFDMDataset.multiview_eval_tiler(layout="none")
    with pytest.raises(ValueError, match="multiview_layout must be one of"):
        GripperheadFDMDataset.multiview_eval_tiler(layout="mosaic")
    with pytest.raises(ValueError, match="multiview_cell_aspect"):
        GripperheadFDMDataset.multiview_eval_tiler(layout="hero", cell_aspect="16:9")
    t = GripperheadFDMDataset.multiview_eval_tiler(layout="Hero-Wrist", wrist_crop_y=7, max_third_person=0)
    assert t.multiview_layout == "hero_wrist" and t.multiview_wrist_crop_y == 1.0 and t.multiview_max_third_person == 1
    assert t.viewpoint == "concat_view" and not t.is_train and not t.photometric_aug_enabled


@pytest.mark.L0
def test_multiview_off_still_stores_only_the_layout(tmp_path, noise) -> None:
    """Tiling-off datasets carry no geometry attributes at all."""
    noise()
    root = make_tree(str(tmp_path / "data"))
    ds = eval_dataset(root, tmp_path, "none", 32, "square")
    assert ds.multiview_layout == "none"
    assert not any(hasattr(ds, a) for a in ("_mv_rects", "_mv_canvas_wh", "_mv_cell_w", "multiview_cell_aspect"))


# ------------------------------------------------------------------ multiview_eval.py (the eval-script API)
@pytest.mark.L0
def test_build_multiview_eval_defaults_are_the_shipped_strip() -> None:
    mv = mve.build_multiview_eval()
    assert mv.tier == "mv_strip3_512_4x3" and mv.canvas_wh == (1536, 384)
    assert mv.rects == ((0, 0, 512, 384), (512, 0, 512, 384), (1024, 0, 512, 384))
    assert mv.expected_roles == ("tp0", "tp1", "wrist") and mv.wrist_crop_y == 1.0
    assert mv.describe()["tier"] == "mv_strip3_512_4x3"
    with pytest.raises(ValueError, match="drops every shown camera"):
        mve.build_multiview_eval(drop_roles="tp0,tp1,wrist")
    with pytest.raises(ValueError, match="unknown role"):
        mve.build_multiview_eval(drop_roles=("tp2",))
    with pytest.raises(ValueError, match="ONLY"):
        mve.build_multiview_eval(tp0_camera="agentview_rgb_1", drop_roles="wrist")


@pytest.mark.L0
def test_compose_episode_equals_the_eval_dataset_items(tmp_path, monkeypatch, noise) -> None:
    noise()
    root = make_tree(str(tmp_path / "data"))
    ds = eval_dataset(root, tmp_path, "strip", 128, "4x3")
    leaf = ds.episodes[0]["path"]
    sample, calls = record_eval_sample(ds, monkeypatch, anchor=7)
    mv = mve.build_multiview_eval(cell_size=128)
    canvas, plan, src_hw = mve.compose_multiview_episode(mv, leaf, chunk=5)
    assert plan == ds._cur_mv and src_hw == {"tp0": (48, 48), "tp1": (48, 48), "wrist": (48, 48)}
    for d, idx, ref in calls:
        if d == leaf:
            assert torch.equal(canvas[:, idx], ref), idx
        else:  # calibration items: the same plan applied to the calibration dir's own cameras
            main, _ = mve.load_multiview_dir(mv, d, plan)
            assert torch.equal(mve.tile_multiview(mv, d, plan, main, idx), ref), idx
    mve.release_multiview(mv)
    assert mv.tiler._mv_frames is None


@pytest.mark.L0
def test_drop_roles_and_tp0_camera_pinning(tmp_path, noise) -> None:
    noise()
    root = make_tree(str(tmp_path / "data"))
    leaf = os.path.join(root, "RubiksCube", "episode_0", "camera_poses_0", "expert")
    full, _, _ = mve.compose_multiview_episode(mve.build_multiview_eval(cell_size=128), leaf)
    mv = mve.build_multiview_eval(cell_size=128, drop_roles="tp1,wrist")
    dropped, plan, _ = mve.compose_multiview_episode(mv, leaf)
    assert plan["dropped"] == frozenset({"tp1", "wrist"}) and plan["slots"] == ["tp0", "tp1", "wrist"]
    rest = mv.rects[0][2]  # slot 0 spans columns [0, rest)
    assert torch.equal(dropped[:, :, :, :rest], full[:, :, :, :rest]) and int(dropped[:, :, :, rest:].max()) == 0
    # pin the SECOND camera as tp0: its pixels land in slot 0, everything else is black
    pinned = mve.build_multiview_eval(cell_size=128, drop_roles="tp1,wrist", tp0_camera="agentview_rgb_1")
    assert mve.main_camera_name(pinned, leaf) == "agentview_rgb_1"
    canvas, plan, src_hw = mve.compose_multiview_episode(pinned, leaf)
    assert list(src_hw) == ["tp0"]
    assert torch.equal(canvas[:, :, :, :rest], full[:, :, :, rest:2 * rest])
    assert int(canvas[:, :, :, rest:].max()) == 0
    # the calibration dir resolves through the same pin
    calib = os.path.join(os.path.dirname(leaf), "calibration")
    main, hw = mve.load_multiview_dir(pinned, calib, plan)
    assert len(main) == T_CAL and list(hw) == ["tp0"]
    # a directory without the pinned camera has no main camera
    with pytest.raises(FileNotFoundError):
        mve.episode_plan(pinned, str(tmp_path))


@pytest.mark.L0
def test_tile_frames_equals_tiling_the_files(tmp_path, noise) -> None:
    fv = noise((36, 64), hw_by_cam={"wrist_rgb": (48, 48)})
    root = make_tree(str(tmp_path / "data"))
    leaf = os.path.join(root, "RubiksCube", "episode_0", "camera_poses_0", "expert")
    frames = {role: fv(os.path.join(leaf, cam, "video.mp4")) for role, cam in zip(("tp0", "tp1", "wrist"), CAMS)}
    for mv in (mve.build_multiview_eval(cell_size=128), mve.build_multiview_eval(cell_size=128, drop_roles="wrist")):
        ref, plan_ref, _ = mve.compose_multiview_episode(mv, leaf)
        got, plan = mve.tile_frames(mv, frames)
        assert plan == plan_ref and torch.equal(got, ref)
        part, _ = mve.tile_frames(mv, frames, indices=[3, 4, 4])
        assert torch.equal(part, ref[:, [3, 4, 4]])
    pinned = mve.build_multiview_eval(cell_size=128, drop_roles="tp1,wrist", tp0_camera="agentview_rgb")
    got, _ = mve.tile_frames(pinned, frames)
    assert torch.equal(got, mve.compose_multiview_episode(pinned, leaf)[0])
    assert "_view_roles" in pinned.tiler.__dict__  # the pin survives an in-memory tiling
    with pytest.raises(ValueError, match="main camera"):
        mve.tile_frames(mv, {"wrist": frames["wrist"]})
