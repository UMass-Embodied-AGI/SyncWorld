# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Multi-camera tiling (``multiview_layout``) on a synthetic two-third-person-camera + wrist tree.

Videos are fake: ``_read_video`` is patched to return a clip whose pixels say WHICH camera of WHICH dir
they came from (channel 0) and WHICH frame (channel 1), so every slot of every item can be fingerprinted.
"""
from __future__ import annotations

import os
import pickle
from collections import Counter

import numpy as np
import pytest
import torch

from cosmos_framework.data.vfm.action.datasets import gripperhead_fdm_dataset as gfd
from cosmos_framework.data.vfm.action.datasets.gripperhead_fdm_dataset import (
    GripperheadFDMDataset,
    get_gripperhead_fdm_sft_dataset,
)

CAM_CODE = {"agentview_rgb": 40, "agentview_rgb_1": 80, "wrist_rgb": 120}
ROLE_OF_CAM = {"agentview_rgb": "tp0", "agentview_rgb_1": "tp1", "wrist_rgb": "wrist"}
DIR_CODE = {"expert": 0, "calibration": 10, "counterfactual_000": 20}
T_EP, T_CAL, SRC = 60, 48, 32


class FakeVideos:
    """Stand-in for ``_read_video``: path -> (T,H,W,3) uint8 fingerprint clip; counts decodes."""

    def __init__(self):
        self.calls: Counter = Counter()
        self.length_override: dict[str, int] = {}
        self.hw_override: dict[str, tuple[int, int]] = {}

    def __call__(self, path: str) -> np.ndarray:
        self.calls[path] = self.calls[path] + 1
        cam = os.path.basename(os.path.dirname(path))
        d = os.path.basename(os.path.dirname(os.path.dirname(path)))
        T = self.length_override.get(cam, T_CAL if d == "calibration" else T_EP)
        H, W = self.hw_override.get(cam, (SRC, SRC))
        clip = np.empty((T, H, W, 3), dtype=np.uint8)
        clip[..., 0] = CAM_CODE[cam] + DIR_CODE.get(d, 0)
        clip[..., 1] = np.arange(T, dtype=np.uint8)[:, None, None]
        clip[..., 2] = 200
        return clip


def _write_pose(d, T):
    mats = np.tile(np.eye(4, dtype=np.float32), (T, 1, 1))
    mats[:, 0, 3] = np.linspace(0.0, 0.1, T)
    with open(os.path.join(d, "pose.pkl"), "wb") as f:
        pickle.dump({"gripper_matrix": mats, "gripper_open": np.ones(T, dtype=np.float32)}, f)


def _make_tree(root, cams=("agentview_rgb", "agentview_rgb_1", "wrist_rgb"),
               calib_cams=("agentview_rgb", "agentview_rgb_1", "wrist_rgb"), n_eps=2, counterfactual=False):
    subs = [("expert", cams, T_EP), ("calibration", calib_cams, T_CAL)]
    if counterfactual:
        subs.append(("counterfactual_000", cams, T_EP))
    for e in range(n_eps):
        unit = os.path.join(root, "OpenDrawer", f"episode_{e}", "camera_poses_0")
        for sub, cs, T in subs:
            d = os.path.join(unit, sub)
            for c in cs:
                os.makedirs(os.path.join(d, c), exist_ok=True)
                open(os.path.join(d, c, "video.mp4"), "wb").close()
            _write_pose(d, T)
    return root


@pytest.fixture
def fake(monkeypatch):
    fv = FakeVideos()
    monkeypatch.setattr(GripperheadFDMDataset, "_read_video", staticmethod(fv))
    return fv


def _ds(root, tmp_path, cls=GripperheadFDMDataset, **kw):
    base = dict(
        num_history_frames=9, num_pred_frames=8, history_frame_stride=2, use_calibration=True,
        calib_num_segments=6, calib_seg_len=5, calib_frame_interval=2, dataset_multiplier=1,
        multiview_layout="strip", multiview_cell_size=SRC, p_null_action=0.0, contact_bias_prob=0.0,
        seed=0, episodes_cache_path=str(tmp_path / "eps_cache.json"),
        # Pin the knobs whose dataset defaults follow the shipped recipe, so each test isolates one feature.
        multiview_cell_aspect="1:1", multiview_random_crop_y=False, multiview_p_drop1=0.0, multiview_p_drop2=0.0,
        photometric_aug_enabled=False, action_source="pose", axis_aug_enabled=False, include_counterfactual=False,
        include_perturb=False, cf_breakpoint_anchor=False, p_include_history=1.0, p_include_calibration=1.0,
    )
    base.update(kw)
    return cls(roots=[str(root)], **base)


def _slot_codes(item: torch.Tensor, ds: GripperheadFDMDataset) -> list[int]:
    """Channel-0 code of each slot (0 = black), asserting each slot is uniform across the item."""
    codes = []
    for x0, y0, w, h in ds._mv_rects:
        tile = item[0, :, y0:y0 + h, x0:x0 + w]
        assert int(tile.min()) == int(tile.max()), "slot is not a single camera"
        codes.append(int(tile.max()))
    return codes


def _decode_roles(codes: list[int]) -> list:
    out = []
    for c in codes:
        if c == 0:
            out.append(None)
            continue
        base = next(c - o for o in DIR_CODE.values() if (c - o) in CAM_CODE.values())
        out.append({v: ROLE_OF_CAM[k] for k, v in CAM_CODE.items()}[base])
    return out


# ------------------------------------------------------------------ layout + consistency
@pytest.mark.L0
@pytest.mark.parametrize("layout,expect_hw", [("strip", (SRC, 3 * SRC)), ("grid", (2 * SRC, 2 * SRC)),
                                              ("hero", (3 * SRC, 2 * SRC)), ("hero_wrist", (3 * SRC, 2 * SRC))])
def test_every_item_is_one_canvas_with_the_same_slot_assignment(tmp_path, fake, layout, expect_hw) -> None:
    root = _make_tree(str(tmp_path / "data"))
    ds = _ds(root, tmp_path, multiview_layout=layout)
    for i in range(6):
        s = ds[i]
        videos = s["video"]
        assert isinstance(videos, list) and len(videos) == 6 + 2       # 6 calib + history + cur+fut
        assert all(v.shape[-2:] == expect_hw and v.dtype == torch.uint8 for v in videos)
        per_item = [_decode_roles(_slot_codes(v, ds)) for v in videos]
        assert all(r == per_item[0] for r in per_item), per_item          # one placement per sample
        roles = per_item[0]
        assert roles[-1] == "wrist"                                        # third_person shuffle
        assert sorted(r for r in roles if r) == ["tp0", "tp1", "wrist"]
        # calib items come from the calibration dir, the rest from the episode leaf
        for v in videos[:6]:
            assert all(c in (0, 50, 90, 130) for c in _slot_codes(v, ds))
        for v in videos[6:]:
            assert all(c in (0, 40, 80, 120) for c in _slot_codes(v, ds))


@pytest.mark.L0
def test_every_camera_shows_the_same_frame_indices(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"))
    ds = _ds(root, tmp_path, multiview_layout="grid")
    v = ds[0]["video"][-1]                                                  # current+future item
    frames = []
    for (x0, y0, w, h), role in zip(ds._mv_rects, ds._cur_mv["slots"]):
        if role is not None:
            frames.append(v[1, :, y0, x0].tolist())
    assert len(frames) == 3 and frames[0] == frames[1] == frames[2]


@pytest.mark.L0
def test_counterfactual_leaves_tile_their_own_cameras(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"), n_eps=1, counterfactual=True)
    ds = _ds(root, tmp_path, include_counterfactual=True, p_include_calibration=1.0)
    own = {"expert": {0, 40, 80, 120}, "counterfactual_000": {0, 60, 100, 140}}
    seen = set()
    for i in range(8):
        s = ds[i]
        kind = os.path.basename(s["path"])
        seen.add(kind)
        for v in s["video"][:6]:                                           # the shared calibration dir
            assert set(_slot_codes(v, ds)) <= {0, 50, 90, 130}
        for v in s["video"][6:]:
            codes = _slot_codes(v, ds)
            assert set(codes) <= own[kind] and sum(c > 0 for c in codes) == 3, (kind, codes)
    assert seen == set(own)


@pytest.mark.L0
def test_the_two_third_person_cameras_swap_across_samples(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"))
    ds = _ds(root, tmp_path, multiview_layout="strip")
    seen = Counter(tuple(_decode_roles(_slot_codes(ds[i]["video"][-1], ds))) for i in range(40))
    assert set(seen) == {("tp0", "tp1", "wrist"), ("tp1", "tp0", "wrist")}


@pytest.mark.L0
def test_eval_is_canonical_and_never_drops(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"))
    ds = _ds(root, tmp_path, multiview_layout="grid", is_train=False,
             multiview_p_drop1=0.5, multiview_p_drop2=0.5)
    for i in range(10):
        assert _decode_roles(_slot_codes(ds[i]["video"][-1], ds)) == ["tp0", "tp1", None, "wrist"]


# ------------------------------------------------------------------ dropout + missing cameras
@pytest.mark.L0
@pytest.mark.parametrize("p1,p2,k", [(1.0, 0.0, 1), (0.0, 1.0, 2)])
def test_dropout_blacks_out_exactly_k_cameras_for_the_whole_sample(tmp_path, fake, p1, p2, k) -> None:
    root = _make_tree(str(tmp_path / "data"))
    ds = _ds(root, tmp_path, multiview_layout="strip", multiview_p_drop1=p1, multiview_p_drop2=p2)
    for i in range(8):
        videos = ds[i]["video"]
        blacks = [tuple(c == 0 for c in _slot_codes(v, ds)) for v in videos]
        assert len(set(blacks)) == 1 and sum(blacks[0]) == k                # same cameras, every item
        assert torch.count_nonzero(videos[-1]) > 0


@pytest.mark.L0
def test_a_missing_second_camera_is_a_black_tile(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"), cams=("agentview_rgb", "wrist_rgb"),
                      calib_cams=("agentview_rgb", "wrist_rgb"))
    ds = _ds(root, tmp_path, multiview_layout="strip", multiview_shuffle="fixed")
    assert _decode_roles(_slot_codes(ds[0]["video"][-1], ds)) == ["tp0", None, "wrist"]


@pytest.mark.L0
def test_a_calibration_dir_without_side_cameras_only_blacks_the_calib_items(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"), calib_cams=("agentview_rgb",))
    ds = _ds(root, tmp_path, multiview_layout="strip", multiview_shuffle="fixed")
    videos = ds[0]["video"]
    assert _decode_roles(_slot_codes(videos[0], ds)) == ["tp0", None, None]
    assert _decode_roles(_slot_codes(videos[-1], ds)) == ["tp0", "tp1", "wrist"]


@pytest.mark.L0
@pytest.mark.parametrize("layout", ["hero", "hero_wrist"])
def test_hero_pixels_big_view_on_top_and_the_wrist_where_the_option_pins_it(tmp_path, fake, layout) -> None:
    """hero: wrist in the bottom-right cell, the two third-person cameras swap between the big top view and the
    bottom-left cell. hero_wrist: wrist is the big top view, the third-person cameras swap along the bottom."""
    root = _make_tree(str(tmp_path / "data"))
    ds = _ds(root, tmp_path, multiview_layout=layout)
    W, H = ds._mv_canvas_wh
    big = (0, 0, W, 2 * SRC)
    bottom_left, bottom_right = (0, 2 * SRC, SRC, SRC), (SRC, 2 * SRC, SRC, SRC)
    fixed, swapping = (bottom_right, big) if layout == "hero" else (big, bottom_left)
    seen = Counter()
    for i in range(24):
        v = ds[i]["video"][-1]
        by_rect = dict(zip(ds._mv_rects, _decode_roles(_slot_codes(v, ds))))
        assert set(by_rect) == {big, bottom_left, bottom_right}
        assert by_rect[fixed] == "wrist"
        seen[by_rect[swapping]] += 1
    assert set(seen) == {"tp0", "tp1"}


@pytest.mark.L0
def test_dropped_calibration_placeholders_are_black_canvases(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"))
    ds = _ds(root, tmp_path, multiview_layout="hero", p_include_calibration=0.0)
    videos = ds[0]["video"]
    assert all(v.shape[-2:] == (3 * SRC, 2 * SRC) for v in videos)
    assert all(torch.count_nonzero(v) == 0 for v in videos[:6]) and torch.count_nonzero(videos[-1]) > 0


@pytest.mark.L0
def test_calibration_holding_none_of_the_surviving_cameras_becomes_the_null_placeholder(
        tmp_path, fake, monkeypatch) -> None:
    """Calib dir has only the main camera; when dropout keeps only tp1 or the wrist, the calib items must be the
    null placeholder (zero video AND zero actions), not black video paired with real calibration actions."""
    root = _make_tree(str(tmp_path / "data"), calib_cams=("agentview_rgb",))
    warnings = []
    monkeypatch.setattr(gfd.log, "warning", lambda msg, *a, **k: warnings.append(msg))
    ds = _ds(root, tmp_path, multiview_layout="strip", multiview_shuffle="fixed", multiview_p_drop2=1.0,
             p_include_calibration=1.0)
    branches = Counter()
    for i in range(16):
        s = ds[i]
        survivors = {r for r in ds._cur_mv["slots"] if r} - ds._cur_mv["dropped"]
        calib_v, calib_a = s["video"][:6], s["action"][:6]
        if survivors == {"tp0"}:
            branches["real"] += 1
            assert all(_slot_codes(v, ds) == [50, 0, 0] for v in calib_v)
            assert any(torch.count_nonzero(a) > 0 for a in calib_a)
        else:
            branches["null"] += 1
            assert all(torch.count_nonzero(v) == 0 for v in calib_v)
            assert all(torch.count_nonzero(a) == 0 for a in calib_a)
        assert torch.count_nonzero(s["video"][-1]) > 0
    assert branches["real"] and branches["null"], branches
    assert not [w for w in warnings if "calib load failed" in str(w)]


@pytest.mark.L0
def test_a_side_camera_length_mismatch_skips_the_sample(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"))
    fake.length_override["agentview_rgb_1"] = T_EP - 3
    ds = _ds(root, tmp_path, multiview_layout="strip", use_calibration=False)
    ds._maybe_reseed()
    with pytest.raises(ValueError, match="agentview_rgb_1"):
        ds._load_sample(0)
    with pytest.raises(RuntimeError, match="failed to load any valid sample"):
        ds[0]                                                               # every episode is bad


# ------------------------------------------------------------------ pixels
@pytest.mark.L0
def test_a_wide_source_is_center_cropped_to_the_slot(tmp_path, fake, monkeypatch) -> None:
    """16:9 wrist: only its central square may reach the tile (the sides are marked 255)."""
    root = _make_tree(str(tmp_path / "data"))
    fake.hw_override["wrist_rgb"] = (36, 64)
    orig = fake.__call__

    def with_marked_sides(path):
        clip = orig(path)
        if "wrist_rgb" in path:
            clip[:, :, :14, 0] = 255
            clip[:, :, -14:, 0] = 255
        return clip

    monkeypatch.setattr(GripperheadFDMDataset, "_read_video", staticmethod(with_marked_sides))
    ds = _ds(root, tmp_path, multiview_layout="strip", multiview_shuffle="fixed", use_calibration=False)
    v = ds[0]["video"][-1]
    x0, y0, w, h = ds._mv_rects[-1]
    wrist = v[0, :, y0:y0 + h, x0:x0 + w].float()
    assert wrist.max() < 130 and wrist.min() > 110


@pytest.mark.L0
@pytest.mark.parametrize("crop_y,top", [(0.0, 0), (0.5, 1), (1.0, 2), (0.75, 1)])
def test_view_tile_crop_y_picks_which_rows_a_too_tall_source_keeps(crop_y, top) -> None:
    frames = np.zeros((1, 8, 8, 3), dtype=np.uint8)
    frames[..., 0] = (np.arange(8, dtype=np.uint8) * 20)[None, :, None]          # row r -> 20 r
    tile = GripperheadFDMDataset._view_tile(frames, [0], 8, 6, crop_y)            # 8x8 -> 8x6: 2 rows go
    rows = (tile[0, 0, :, 0] * 255).round().long().tolist()
    assert rows == [20 * r for r in range(top, top + 6)]


@pytest.mark.L0
def test_view_tile_crop_y_leaves_the_side_crop_of_a_wide_source_centered() -> None:
    frames = np.zeros((1, 6, 12, 3), dtype=np.uint8)
    frames[..., 0] = (np.arange(12, dtype=np.uint8) * 20)[None, None, :]         # column c -> 20 c
    for crop_y in (0.0, 1.0):
        tile = GripperheadFDMDataset._view_tile(frames, [0], 8, 6, crop_y)         # 12x6 -> 8x6: 2 columns a side
        assert (tile[0, 0, 0] * 255).round().long().tolist() == [20 * c for c in range(2, 10)]


def _row_marked(fake):
    """Every camera's channel 2 says the SOURCE ROW (5 r), so a tile's first row reveals where its crop starts."""
    def read(path):
        clip = fake(path)
        clip[..., 2] = (np.arange(clip.shape[1], dtype=np.uint8) * 5)[None, :, None]
        return clip
    return read


@pytest.mark.L0
@pytest.mark.parametrize("layout", ["strip", "hero", "hero_wrist"])
@pytest.mark.parametrize("crop_y", [None, 0.5, 0.0])
def test_4x3_cells_crop_only_the_wrist_at_its_anchor(tmp_path, fake, monkeypatch, layout, crop_y) -> None:
    """Square sources in 4:3 cells lose a quarter of their rows: the wrist loses them per multiview_wrist_crop_y
    (default 1.0 = all from the top, keeping the gripper at the bottom), the third-person views stay centered."""
    root = _make_tree(str(tmp_path / "data"))
    monkeypatch.setattr(GripperheadFDMDataset, "_read_video", staticmethod(_row_marked(fake)))
    kw = {} if crop_y is None else {"multiview_wrist_crop_y": crop_y}
    ds = _ds(root, tmp_path, multiview_layout=layout, multiview_cell_aspect="4:3", multiview_shuffle="fixed",
             use_calibration=False, **kw)
    lost = SRC // 4                                                       # 32x32 -> a 32x24 unit cell
    want_top = {"tp0": lost // 2, "tp1": lost // 2, "wrist": lost if crop_y is None else int(lost * crop_y)}
    v = ds[0]["video"][-1]
    roles = _decode_roles(_slot_codes(v, ds))
    assert sorted(roles) == ["tp0", "tp1", "wrist"]
    for (x0, y0, w, h), role in zip(ds._mv_rects, roles):
        col = v[2, 0, y0:y0 + h, x0].long()                               # (C,L,H,W): channel 2, frame 0
        first, last = int(col[0]), int(col[-1])
        if h == 3 * SRC // 4:                                            # a unit cell: no resize, exact rows
            assert (first, last) == (5 * want_top[role], 5 * (want_top[role] + h - 1)), (role, first, last)
        else:                                                             # the 2x2 big cell: resized x2
            assert abs(first - 5 * want_top[role]) <= 3 and abs(last - 5 * (want_top[role] + h // 2 - 1)) <= 3, (
                role, first, last)


@pytest.mark.L0
def test_wrist_crop_y_is_clamped_to_the_frame(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"))
    assert _ds(root, tmp_path, multiview_wrist_crop_y="3").multiview_wrist_crop_y == 1.0
    assert _ds(root, tmp_path, multiview_wrist_crop_y=-1).multiview_wrist_crop_y == 0.0


# ------------------------------------------------------------------ crop-anchor augmentation
LOST = SRC // 4                                                           # a 32x32 source in a 32x24 cell


def _assert_tile_tops(item, ds, want, ctx=None):
    """Each painted slot's crop starts at source row ``want[role]`` (read from ``_row_marked``'s channel 2); the
    2x2 big cell is resized x2, so its first row is only checked to within a row. Returns the roles seen."""
    roles = _decode_roles(_slot_codes(item, ds))
    for (x0, y0, w, h), role in zip(ds._mv_rects, roles):
        if role is None:
            continue
        top = float(item[2, 0, y0, x0]) / 5
        tol = 0 if h == 3 * SRC // 4 else 0.6
        assert abs(top - want[role]) <= tol, (role, top, want[role], ctx)
    return roles


@pytest.mark.L0
@pytest.mark.parametrize("layout,shuffle", [("strip", "third_person"), ("strip", "all"), ("hero_wrist", "all")])
def test_random_crop_y_is_one_anchor_per_camera_shared_by_calib_history_and_current(
        tmp_path, fake, monkeypatch, layout, shuffle) -> None:
    """Every camera's crop starts at int(LOST * its plan anchor) in EVERY item of the sample (calibration, history,
    current+future), wherever the camera is placed; the anchors sit in their camera's range."""
    root = _make_tree(str(tmp_path / "data"))
    monkeypatch.setattr(GripperheadFDMDataset, "_read_video", staticmethod(_row_marked(fake)))
    ds = _ds(root, tmp_path, multiview_layout=layout, multiview_cell_aspect="4:3", multiview_shuffle=shuffle,
             multiview_random_crop_y=True, p_include_calibration=1.0)
    by_leaf: dict = {}
    for i in range(12):
        sample = ds[i]
        videos, plan = sample["video"], ds._cur_mv
        assert set(plan["crop_y"]) == {"tp0", "tp1", "wrist"}
        assert 0.3 <= plan["crop_y"]["tp0"] <= 0.65 and 0.3 <= plan["crop_y"]["tp1"] <= 0.65
        assert 0.5 <= plan["crop_y"]["wrist"] <= 1.0
        want = {r: int(LOST * a) for r, a in plan["crop_y"].items()}
        assert len(videos) == 8                                           # 6 calibration + history + current
        for v in videos:
            assert any(_assert_tile_tops(v, ds, want, (i, plan)))         # no null placeholder slipped in
        by_leaf.setdefault(sample["path"], []).append(tuple(sorted(plan["crop_y"].items())))
    assert all(len(set(v)) == len(v) > 1 for v in by_leaf.values()), by_leaf  # a fresh draw for every sample


@pytest.mark.L0
def test_random_crop_y_draws_are_independent_per_camera_and_span_their_ranges(tmp_path, fake) -> None:
    """Planning only (no decode), on a leaf with THREE third-person cameras: every one of them draws from the
    third-person range, the wrist from its own; draws are uniform, independent across cameras and samples, and
    come from the rng handed in (so the per-worker reseed of ``self.rng`` covers them)."""
    root = _make_tree(str(tmp_path / "data"), cams=("agentview_rgb", "agentview_rgb_1", "agentview_rgb_2", "wrist_rgb"))
    ds = _ds(root, tmp_path, multiview_random_crop_y=True, multiview_crop_y_range_third_person=(0.2, 0.6),
             multiview_crop_y_range_wrist="0.7,0.9")
    leaf = ds.episodes[0]["path"]
    roles = ("tp0", "tp1", "tp2", "wrist")
    rng = gfd.random.Random(0)
    plans = [ds._multiview_plan(leaf, rng) for _ in range(3000)]
    assert all(set(p["crop_y"]) == set(roles) for p in plans)
    a = np.array([[p["crop_y"][r] for r in roles] for p in plans])
    for col, (lo, hi) in zip(a.T, [(0.2, 0.6)] * 3 + [(0.7, 0.9)]):
        assert lo <= col.min() and col.max() <= hi
        deciles = np.histogram(col, bins=10, range=(lo, hi))[0] / len(col)
        assert np.abs(deciles - 0.1).max() < 0.02, deciles                # uniform, tails included
    corr = np.corrcoef(a.T)
    assert np.abs(corr[np.triu_indices(len(roles), 1)]).max() < 0.06      # independent across cameras
    assert len({tuple(r) for r in a}) == len(a)                           # and across samples
    # the draws come from the rng passed in: same seed -> same anchors, other seed -> other anchors
    assert ds._multiview_plan(leaf, gfd.random.Random(7))["crop_y"] == ds._multiview_plan(leaf, gfd.random.Random(7))["crop_y"]
    assert ds._multiview_plan(leaf, gfd.random.Random(7))["crop_y"] != ds._multiview_plan(leaf, gfd.random.Random(8))["crop_y"]
    ds.rng = gfd.random.Random(7)
    ds._sample_multiview_plan(leaf)
    assert ds._cur_mv["crop_y"] == ds._multiview_plan(leaf, gfd.random.Random(7))["crop_y"]


@pytest.mark.L0
def test_random_crop_y_leaves_the_slot_and_dropout_draws_unchanged(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"))
    kw = dict(multiview_layout="hero", multiview_p_drop1=0.3, multiview_p_drop2=0.2)
    on = _ds(root, tmp_path, multiview_random_crop_y=True, **kw)
    off = _ds(root, tmp_path, **kw)
    leaf = on.episodes[0]["path"]
    for k in range(50):
        p_on = on._multiview_plan(leaf, gfd.random.Random(k))
        p_off = off._multiview_plan(leaf, gfd.random.Random(k))
        assert (p_on["slots"], p_on["dropped"]) == (p_off["slots"], p_off["dropped"])
        assert "crop_y" in p_on and "crop_y" not in p_off


@pytest.mark.L0
@pytest.mark.parametrize("wrist_crop_y", [None, 0.25])
@pytest.mark.parametrize("is_train,random_crop_y", [(False, True), (True, False)])
def test_eval_and_augmentation_off_use_the_fixed_anchors(tmp_path, fake, monkeypatch, is_train, random_crop_y,
                                                         wrist_crop_y) -> None:
    """The fixed anchors (third-person 0.5, wrist multiview_wrist_crop_y, default 1.0), NOT e.g. the midpoints of the
    ranges: those are (0.75, 0.75) here, which no expected top below matches."""
    root = _make_tree(str(tmp_path / "data"))
    monkeypatch.setattr(GripperheadFDMDataset, "_read_video", staticmethod(_row_marked(fake)))
    kw = {} if wrist_crop_y is None else {"multiview_wrist_crop_y": wrist_crop_y}
    ds = _ds(root, tmp_path, multiview_layout="strip", multiview_cell_aspect="4:3", multiview_shuffle="fixed",
             multiview_random_crop_y=random_crop_y, multiview_crop_y_range_third_person=(0.6, 0.9),
             is_train=is_train, p_include_calibration=1.0, **kw)
    want = {"tp0": LOST // 2, "tp1": LOST // 2, "wrist": int(LOST * (1.0 if wrist_crop_y is None else wrist_crop_y))}
    assert int(LOST * 0.75) not in (want["tp0"], want["wrist"])
    for i in range(4):
        videos = ds[i]["video"]
        assert "crop_y" not in ds._cur_mv
        for v in videos:
            assert sorted(_assert_tile_tops(v, ds, want)) == ["tp0", "tp1", "wrist"]


@pytest.mark.L0
def test_crop_y_ranges_are_validated(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"))
    ds = _ds(root, tmp_path, multiview_crop_y_range_third_person=("-1", "2"), multiview_crop_y_range_wrist="0.9:0.9")
    assert ds.multiview_crop_y_range_third_person == (0.0, 1.0) and ds.multiview_crop_y_range_wrist == (0.9, 0.9)
    with pytest.raises(ValueError, match="lo <= hi"):
        _ds(root, tmp_path, multiview_crop_y_range_wrist=(1.0, 0.5))
    with pytest.raises(ValueError, match=r"\[lo, hi\]"):
        _ds(root, tmp_path, multiview_crop_y_range_third_person=(0.5,))


@pytest.mark.L0
def test_photometric_jitter_leaves_empty_and_dropped_slots_black(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"))
    ds = _ds(root, tmp_path, multiview_layout="grid", multiview_shuffle="fixed", photometric_aug_enabled=True,
             multiview_p_drop1=1.0)
    ds.p_brightness = ds.p_contrast = ds.p_saturation = ds.p_gaussian_noise = 1.0
    for i in range(4):
        v = ds[i]["video"][-1]
        codes = _slot_codes_loose(v, ds)
        black = [x0 for (x0, y0, w, h), c in zip(ds._mv_rects, codes) if c == 0]
        assert len(black) == 2                                              # the empty cell + 1 dropped
        for (x0, y0, w, h) in ds._mv_rects:
            tile = v[:, :, y0:y0 + h, x0:x0 + w]
            if int(tile.max()) == 0:
                assert torch.count_nonzero(tile) == 0


@pytest.mark.L0
def test_photometric_jitter_is_one_draw_shared_by_every_tile_and_item(tmp_path, fake) -> None:
    """Brightness only: every camera tile of every item (calib included) gets the same shift, and it is applied."""
    root = _make_tree(str(tmp_path / "data"))
    ds = _ds(root, tmp_path, multiview_layout="grid", multiview_shuffle="fixed", photometric_aug_enabled=True,
             p_include_calibration=1.0)
    ds.p_brightness, ds.p_contrast, ds.p_saturation, ds.p_gaussian_noise = 1.0, 0.0, 0.0, 0.0
    shifted = 0
    for i in range(4):
        values = set()
        for v in ds[i]["video"]:
            for (x0, y0, w, h), role in zip(ds._mv_rects, ds._cur_mv["slots"]):
                if role is not None:
                    values |= set(v[2, :, y0:y0 + h, x0:x0 + w].unique().tolist())   # channel 2 is 200 raw
        assert len(values) == 1, values
        shifted += values != {200}
    assert shifted >= 3


def _slot_codes_loose(item, ds):
    return [int(item[:, :, y0:y0 + h, x0:x0 + w].max()) for x0, y0, w, h in ds._mv_rects]


# ------------------------------------------------------------------ decode budget
@pytest.mark.L0
def test_each_side_camera_is_decoded_once_per_sample(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"), n_eps=1)
    ds = _ds(root, tmp_path, multiview_layout="strip")
    ds[0]
    assert fake.calls and max(fake.calls.values()) == 1
    assert len(fake.calls) == 6                                             # 3 cameras x (episode + calib)
    assert ds._mv_frames is None                                            # released after the sample


@pytest.mark.L0
def test_planning_without_the_main_camera_file_raises(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"), n_eps=1)
    ds = _ds(root, tmp_path, multiview_layout="strip")
    empty = tmp_path / "gone"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no main camera"):
        ds._multiview_plan(str(empty), None)


# ------------------------------------------------------------------ off / guards / factory
@pytest.mark.L0
def test_off_consumes_no_randomness_and_keeps_the_square_view(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"))
    ds = _ds(root, tmp_path, multiview_layout="none")
    state = ds.rng.getstate()
    ds._sample_multiview_plan("unused")
    assert ds.rng.getstate() == state and ds._cur_mv is None
    v = ds[0]["video"][-1]
    assert v.shape[-2:] == (SRC, SRC) and int(v[0].max()) == 40            # main camera only


@pytest.mark.L0
def test_multiview_rejects_use_wrist(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"))
    with pytest.raises(ValueError, match="use_wrist"):
        _ds(root, tmp_path, use_wrist=True)


@pytest.mark.L0
def test_factory_switches_to_the_tier_and_passes_string_config_values(tmp_path, fake) -> None:
    root = _make_tree(str(tmp_path / "data"))
    kw = dict(roots=[root], episodes_cache_path=str(tmp_path / "c.json"), num_history_frames=9,
              num_pred_frames=8, history_frame_stride=2, use_calibration="true", dataset_multiplier=1,
              tokenizer_config=None)
    # hero default (cell 0) = a 512-px short side, independent of the base resolution
    ds = get_gripperhead_fdm_sft_dataset(resolution="512", multiview_layout="hero", multiview_cell_size="0",
                                         multiview_cell_aspect="4x3", multiview_max_third_person="2",
                                         multiview_p_drop1="0.1", multiview_p_drop2="0.05", **kw)
    assert ds._resolution == "mv_hero_256_4x3"
    inner = ds._dataset
    assert inner._mv_canvas_wh == (512, 576) and inner.multiview_p_drop2 == pytest.approx(0.05)
    assert inner.multiview_wrist_crop_y == 1.0                               # default: keep the gripper rows
    centered = get_gripperhead_fdm_sft_dataset(resolution="256", multiview_layout="hero", multiview_cell_size="0",
                                               multiview_cell_aspect="4x3", multiview_wrist_crop_y="0.5", **kw)
    assert centered._dataset.multiview_wrist_crop_y == 0.5
    assert inner.multiview_random_crop_y is True                             # the shipped recipe's crop jitter
    assert inner.multiview_crop_y_range_third_person == (0.3, 0.65) and inner.multiview_crop_y_range_wrist == (0.5, 1.0)
    # config values may arrive as strings
    for flag, want in (("True", True), ("true", True), ("false", False), ("0", False)):
        aug = get_gripperhead_fdm_sft_dataset(
            resolution="256", multiview_layout="hero", multiview_cell_size="0", multiview_cell_aspect="4x3",
            multiview_random_crop_y=flag, multiview_crop_y_range_third_person=["0.3", "0.8"],
            multiview_crop_y_range_wrist=["0.6", "1.0"], **kw)._dataset
        assert aug.multiview_random_crop_y is want, flag
        assert aug.multiview_crop_y_range_third_person == (0.3, 0.8) and aug.multiview_crop_y_range_wrist == (0.6, 1.0)
    hw = get_gripperhead_fdm_sft_dataset(resolution="256", multiview_layout="hero-wrist", multiview_cell_size="0",
                                         multiview_cell_aspect="1:1", **kw)
    assert hw._resolution == "mv_hero_wrist_256" and hw._dataset._mv_canvas_wh == (512, 768)
    strip = get_gripperhead_fdm_sft_dataset(resolution="384", multiview_layout="strip", multiview_cell_size="0",
                                            multiview_cell_aspect="1:1", **kw)
    assert strip._resolution == "mv_strip3_384"                        # strip/grid keep cell = resolution
    off = get_gripperhead_fdm_sft_dataset(resolution="256", multiview_layout="none", **kw)
    assert off._resolution == "256" and off._dataset.multiview_layout == "none"
    with pytest.raises(ValueError, match="not a supported size"):
        get_gripperhead_fdm_sft_dataset(resolution="256", multiview_layout="grid", multiview_cell_size=512,
                                        multiview_cell_aspect="1:1", **kw)
    with pytest.raises(ValueError, match="use_wrist"):
        get_gripperhead_fdm_sft_dataset(resolution="256", multiview_layout="grid", use_wrist=True, **kw)
    default = get_gripperhead_fdm_sft_dataset(**kw)
    assert default._resolution == "mv_strip3_512_4x3" and default._dataset._mv_canvas_wh == (1536, 384)


@pytest.mark.L0
def test_view_roles_follow_the_main_camera_name(tmp_path, fake) -> None:
    d = tmp_path / "leaf"
    for c in ("front_rgb", "front_rgb_1", "front_rgb_2", "eye_in_hand_rgb", "agentview_rgb_1"):
        (d / c).mkdir(parents=True)
        (d / c / "video.mp4").touch()
    ds = object.__new__(GripperheadFDMDataset)
    roles = ds._view_roles(str(d))
    assert {k: os.path.basename(os.path.dirname(v)) for k, v in roles.items()} == {
        "tp0": "front_rgb", "tp1": "front_rgb_1", "tp2": "front_rgb_2", "wrist": "eye_in_hand_rgb"}
