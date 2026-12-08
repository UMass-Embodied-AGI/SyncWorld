# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import random
from collections import Counter

import pytest
import torch

from cosmos_framework.data.vfm.action import view_tiling as vt
from cosmos_framework.data.vfm.action.transforms import find_closest_target_size, reflection_pad_to_target
from cosmos_framework.data.vfm.utils import VIDEO_RES_SIZE_INFO
from cosmos_framework.utils.vfm.data_utils import get_vision_data_resolution

TP = [vt.tp_role(0), vt.tp_role(1)]
W_ = vt.WRIST_ROLE


def _plan(layout, *, tp=TP, wrist=True, shuffle="fixed", rng=None, p1=0.0, p2=0.0, max_tp=None, n=None):
    n = n if n is not None else vt.num_slots(layout, 2)
    areas = [w * h for _, _, w, h in vt.layout_slots(layout, n)]
    return vt.plan_slots(n, tp, wrist, slot_areas=areas, shuffle=shuffle, rng=rng,
                         p_drop1=p1, p_drop2=p2, max_third_person=max_tp)


# ------------------------------------------------------------------ geometry
@pytest.mark.L0
@pytest.mark.parametrize(
    "layout,cell,aspect,expect_wh",
    [
        ("strip", 256, (1, 1), (768, 256)),
        ("grid", 256, (1, 1), (512, 512)),
        ("hero", 256, (1, 1), (512, 768)),
        ("hero", 128, (1, 1), (256, 384)),
        ("hero_wrist", 256, (1, 1), (512, 768)),
        ("strip", 256, (4, 3), (768, 192)),
        ("grid", 256, (4, 3), (512, 384)),
        ("hero", 256, (4, 3), (512, 576)),
        ("hero_wrist", 256, (4, 3), (512, 576)),
    ],
)
def test_canvas_size(layout, cell, aspect, expect_wh) -> None:
    assert vt.canvas_size(layout, cell, aspect, vt.num_slots(layout, 2)) == expect_wh


@pytest.mark.L0
@pytest.mark.parametrize("layout", vt.MULTIVIEW_LAYOUTS)
@pytest.mark.parametrize("aspect", [(1, 1), (4, 3)])
def test_slots_tile_the_canvas_without_overlap(layout, aspect) -> None:
    n = vt.num_slots(layout, 2)
    W, H = vt.canvas_size(layout, 256, aspect, n)
    cover = torch.zeros(H, W, dtype=torch.int32)
    for x0, y0, w, h in vt.slot_pixel_rects(layout, 256, aspect, n):
        assert w * aspect[1] == h * aspect[0]            # every slot keeps the cell aspect
        cover[y0:y0 + h, x0:x0 + w] += 1
    assert int(cover.min()) == 1 and int(cover.max()) == 1


@pytest.mark.L0
def test_the_last_slot_is_the_wrist_slot_and_hero_slot0_is_big() -> None:
    assert vt.layout_slots("hero", 3)[0] == (0, 0, 2, 2)
    assert vt.num_slots("strip", 2) == 3 and vt.num_slots("strip", 3) == 4


@pytest.mark.L0
def test_heroes_put_the_big_view_on_top() -> None:
    """hero: third-person big on top, wrist bottom-right. hero_wrist: wrist big on top, third-person below."""
    assert vt.layout_slots("hero", 3) == [(0, 0, 2, 2), (0, 2, 1, 1), (1, 2, 1, 1)]
    assert vt.layout_slots("hero_wrist", 3) == [(0, 2, 1, 1), (1, 2, 1, 1), (0, 0, 2, 2)]
    for aspect in [(1, 1), (4, 3)]:
        W, H = vt.canvas_size("hero", 256, aspect, 3)
        x0, y0, w, h = vt.slot_pixel_rects("hero", 256, aspect, 3)[-1]          # hero's wrist slot
        assert (x0 + w, y0 + h) == (W, H)
        x0, y0, w, h = vt.slot_pixel_rects("hero_wrist", 256, aspect, 3)[-1]    # hero_wrist's wrist slot
        assert (x0, y0, w, h) == (0, 0, W, 2 * vt.cell_hw(256, aspect)[0])


@pytest.mark.L0
@pytest.mark.parametrize("layout", vt.HERO_LAYOUTS)
@pytest.mark.parametrize("aspect", [(1, 1), (4, 3)])
@pytest.mark.parametrize("resolution", ["256", "512", 384])
def test_default_hero_cell_gives_a_512_short_side_whatever_the_resolution(layout, aspect, resolution) -> None:
    cw = vt.default_cell_width(layout, resolution)
    W, H = vt.canvas_size(layout, cw, aspect, 3)
    assert min(W, H) == vt.HERO_SHORT_SIDE == 512
    assert vt.tier_key(layout, cw, aspect, 3) in VIDEO_RES_SIZE_INFO


@pytest.mark.L0
def test_default_cell_of_strip_and_grid_is_the_resolution() -> None:
    assert vt.default_cell_width("strip", "256") == 256 and vt.default_cell_width("grid", 384) == 384


@pytest.mark.L0
def test_cell_hw_rejects_fractional_heights() -> None:
    with pytest.raises(ValueError):
        vt.cell_hw(130, (4, 3))


# ------------------------------------------------------------------ tiers
@pytest.mark.L0
def test_every_multiview_tier_is_registered_single_bucket_token_aligned_and_has_a_shift_bucket() -> None:
    tiers = vt.multiview_tiers()
    assert tiers, "no multiview tiers generated"
    for key, buckets in tiers.items():
        assert VIDEO_RES_SIZE_INFO[key] == buckets
        assert len(buckets) == 1
        (W, H), = buckets.values()
        assert W % 32 == 0 and H % 32 == 0, key          # one latent token = 16 px VAE x 2 patchify
        assert get_vision_data_resolution((H, W)) in ("256", "480", "720"), key


@pytest.mark.L0
@pytest.mark.parametrize(
    "key,wh", [("mv_strip3_256", (768, 256)), ("mv_grid_256", (512, 512)), ("mv_hero_256", (512, 768)),
               ("mv_hero_192", (384, 576)), ("mv_grid_256_4x3", (512, 384)), ("mv_strip3_256_4x3", (768, 192)),
               ("mv_hero_256_4x3", (512, 576)), ("mv_hero_wrist_256", (512, 768)),
               ("mv_hero_wrist_256_4x3", (512, 576))],
)
def test_known_tiers(key, wh) -> None:
    assert list(VIDEO_RES_SIZE_INFO[key].values()) == [wh]


@pytest.mark.L0
def test_the_768_shift_bucket_is_never_generated() -> None:
    assert "mv_grid_512" not in VIDEO_RES_SIZE_INFO       # 1024x1024 -> "768", missing from the nano tables
    assert "mv_hero_512_4x3" not in VIDEO_RES_SIZE_INFO   # 1024x1152: short side over 960


@pytest.mark.L0
@pytest.mark.parametrize("layout", vt.MULTIVIEW_LAYOUTS)
@pytest.mark.parametrize("aspect", [(1, 1), (4, 3)])
def test_the_transform_passes_a_rendered_canvas_through_unchanged(layout, aspect) -> None:
    """The dataset renders the canvas at its tier size, so the transform must neither resize nor pad."""
    n = vt.num_slots(layout, 2)
    W, H = vt.canvas_size(layout, 256, aspect, n)
    tier = vt.tier_key(layout, 256, aspect, n)
    assert find_closest_target_size(H, W, tier) == (W, H)
    video = torch.randint(0, 255, (3, 5, H, W), dtype=torch.uint8)
    out = reflection_pad_to_target({"video": video.clone()}, ["video"], True, W, H)
    assert torch.equal(out["video"], video)
    assert out["image_size"].tolist() == [H, W, H, W]


@pytest.mark.L0
def test_parsers() -> None:
    for off in ("none", "", "None", "false", "off", None):
        assert vt.parse_layout(off) == "none"
    assert vt.parse_layout(" Hero ") == "hero"
    assert vt.parse_layout("hero_wrist") == vt.parse_layout("Hero-Wrist") == "hero_wrist"
    assert vt.parse_cell_aspect("square") == (1, 1) and vt.parse_cell_aspect("4x3") == (4, 3)
    assert vt.parse_cell_aspect("4:3") == (4, 3)
    assert vt.parse_shuffle("third-person") == "third_person"
    for bad in (lambda: vt.parse_layout("mosaic"), lambda: vt.parse_cell_aspect("16:9"),
                lambda: vt.parse_shuffle("random")):
        with pytest.raises(ValueError):
            bad()


@pytest.mark.L0
def test_parse_crop_range() -> None:
    from omegaconf import OmegaConf
    assert vt.parse_crop_range((0.15, 0.85)) == (0.15, 0.85)
    assert vt.parse_crop_range(["0.5", "1.0"]) == (0.5, 1.0)                  # config interpolations resolve to strings
    assert vt.parse_crop_range(OmegaConf.create({"r": ["0.2", 0.4]}).r) == (0.2, 0.4)
    assert vt.parse_crop_range("0.3,0.7") == vt.parse_crop_range(" 0.3 : 0.7 ") == (0.3, 0.7)
    assert vt.parse_crop_range((-0.5, 2)) == (0.0, 1.0)                       # clamped to the frame
    assert vt.parse_crop_range((0.6, 0.6)) == (0.6, 0.6)                      # degenerate = a fixed anchor
    for bad in ((0.9, 0.1), (0.5,), "0.1,0.2,0.3", "0.5"):
        with pytest.raises(ValueError):
            vt.parse_crop_range(bad, "r")


# ------------------------------------------------------------------ plan_slots
@pytest.mark.L0
def test_deterministic_plans_are_canonical() -> None:
    assert _plan("strip") == ([TP[0], TP[1], W_], frozenset())
    assert _plan("grid") == ([TP[0], TP[1], None, W_], frozenset())
    assert _plan("hero") == ([TP[0], TP[1], W_], frozenset())
    assert _plan("hero_wrist") == ([TP[0], TP[1], W_], frozenset())
    assert _plan("strip", wrist=False) == ([TP[0], TP[1], None], frozenset())
    # eval never drops, even with dropout configured
    assert _plan("strip", p1=1.0)[1] == frozenset()


@pytest.mark.L0
def test_fixed_without_dropout_consumes_no_randomness() -> None:
    rng = random.Random(3)
    state = rng.getstate()
    for layout in vt.MULTIVIEW_LAYOUTS:
        _plan(layout, rng=rng)
    assert rng.getstate() == state


@pytest.mark.L0
def test_third_person_shuffle_keeps_the_wrist_and_varies_the_rest() -> None:
    rng = random.Random(0)
    seen = Counter()
    for _ in range(400):
        slots, _ = _plan("strip", shuffle="third_person", rng=rng)
        assert slots[-1] == W_
        seen[tuple(slots)] += 1
    assert set(seen) == {(TP[0], TP[1], W_), (TP[1], TP[0], W_)}
    assert min(seen.values()) > 150


@pytest.mark.L0
def test_grid_third_person_shuffle_moves_the_empty_cell_around() -> None:
    rng = random.Random(1)
    empty = Counter()
    for _ in range(600):
        slots, _ = _plan("grid", shuffle="third_person", rng=rng)
        assert slots[-1] == W_ and sorted(r for r in slots[:3] if r) == TP
        empty[slots.index(None)] += 1
    assert set(empty) == {0, 1, 2} and min(empty.values()) > 120


@pytest.mark.L0
def test_all_shuffle_puts_the_wrist_everywhere() -> None:
    rng = random.Random(2)
    wrist_at = Counter()
    for _ in range(600):
        slots, _ = _plan("strip", shuffle="all", rng=rng)
        assert sorted(slots) == sorted(TP + [W_])
        wrist_at[slots.index(W_)] += 1
    assert set(wrist_at) == {0, 1, 2} and min(wrist_at.values()) > 120


@pytest.mark.L0
def test_hero_third_person_shuffle_pins_the_wrist_bottom_right_and_swaps_big_and_bottom_left() -> None:
    rng = random.Random(6)
    big = Counter()
    for _ in range(400):
        slots, _ = _plan("hero", shuffle="third_person", rng=rng)
        assert slots[2] == W_ and sorted(slots[:2]) == TP
        big[slots[0]] += 1
    assert set(big) == set(TP) and min(big.values()) > 150


@pytest.mark.L0
def test_hero_wrist_third_person_shuffle_keeps_the_wrist_big_and_swaps_the_bottom_cells() -> None:
    rng = random.Random(7)
    left = Counter()
    for _ in range(400):
        slots, _ = _plan("hero_wrist", shuffle="third_person", rng=rng)
        assert slots[2] == W_ and sorted(slots[:2]) == TP
        left[slots[0]] += 1
    assert set(left) == set(TP) and min(left.values()) > 150


@pytest.mark.L0
@pytest.mark.parametrize("shuffle", ["fixed", "third_person"])
def test_hero_wrist_keeps_the_big_cell_for_the_wrist_even_without_one(shuffle) -> None:
    rng = random.Random(8)
    for _ in range(50):
        slots, _ = _plan("hero_wrist", wrist=False, shuffle=shuffle, rng=rng)
        assert slots[2] is None and sorted(slots[:2]) == TP


@pytest.mark.L0
@pytest.mark.parametrize("shuffle", vt.MULTIVIEW_SHUFFLES)
def test_views_fill_the_largest_slot_first(shuffle) -> None:
    """hero with one third-person camera + wrist: the big cell is never the empty one."""
    rng = random.Random(4)
    for _ in range(200):
        slots, _ = _plan("hero", tp=TP[:1], shuffle=shuffle, rng=rng)
        assert slots[0] is not None


@pytest.mark.L0
def test_max_third_person_caps_the_shown_cameras() -> None:
    tp3 = [vt.tp_role(k) for k in range(3)]
    assert _plan("grid", tp=tp3)[0] == [tp3[0], tp3[1], tp3[2], W_]          # grid fits 3 ...
    assert _plan("grid", tp=tp3, max_tp=2)[0] == [tp3[0], tp3[1], None, W_]  # ... unless capped
    rng = random.Random(5)
    subsets = Counter()
    for _ in range(300):
        slots, _ = _plan("strip", tp=tp3, shuffle="fixed", rng=rng, max_tp=2)
        shown = [r for r in slots[:2]]
        assert shown == sorted(shown, key=tp3.index)                          # canonical order kept
        subsets[tuple(shown)] += 1
    assert len(subsets) == 3


@pytest.mark.L0
@pytest.mark.parametrize("layout", vt.MULTIVIEW_LAYOUTS)
def test_dropout_rates_and_never_all(layout) -> None:
    rng = random.Random(6)
    k_counts = Counter()
    N = 4000
    for _ in range(N):
        slots, dropped = _plan(layout, shuffle="third_person", rng=rng, p1=0.2, p2=0.1)
        shown = [r for r in slots if r is not None]
        assert dropped <= set(shown) and len(dropped) < len(shown)
        k_counts[len(dropped)] += 1
    assert abs(k_counts[1] / N - 0.2) < 0.03
    assert abs(k_counts[2] / N - 0.1) < 0.03


@pytest.mark.L0
def test_dropout_clamps_to_leave_one_view() -> None:
    rng = random.Random(7)
    for _ in range(100):
        slots, dropped = _plan("strip", tp=TP[:1], rng=rng, p2=1.0)         # only 2 shown views
        assert len(dropped) == 1
    for _ in range(20):
        slots, dropped = _plan("strip", tp=TP[:1], wrist=False, rng=rng, p1=1.0)  # 1 shown view
        assert dropped == frozenset()
