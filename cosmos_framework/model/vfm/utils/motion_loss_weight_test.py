# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Motion-weighted video flow loss (``video_motion_weight``): scores, weights, multiview slots and config checks.

The model-side wiring is tested in
``model/vfm/omni_mot_model_motion_weight_test.py``.
"""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.configs.base.defaults.model_config import RectifiedFlowTrainingConfig
from cosmos_framework.data.vfm.action import view_tiling
from cosmos_framework.model.vfm.algorithm.loss.flow_matching import compute_flow_matching_loss
from cosmos_framework.model.vfm.diffusion.rectified_flow import RectifiedFlow
from cosmos_framework.model.vfm.utils.motion_loss_weight import (
    anchor_motion_scores,
    anchor_motion_token_weights,
    empty_views,
    motion_token_weights,
    per_view_motion_token_weights,
    predicted_motion_scores,
    validate_video_motion_weight_config,
    view_latent_boxes,
)

pytestmark = [pytest.mark.level(0), pytest.mark.gpus(0)]
FUTURE = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]).reshape(5, 1, 1)  # anchor clean, four loss-bearing latents


def _video(moving_frames=(), value=1.0) -> torch.Tensor:
    """17 frames of a static gray 64x64 scene; a 16x16 block (latent cell (1, 2)) changes in ``moving_frames``."""
    pixels = torch.full((3, 17, 64, 64), -0.2)
    for frame in moving_frames:
        pixels[:, frame, 16:32, 32:48] = value
    return pixels


# ------------------------------------------------------------------------------------------- single-canvas


def test_weights_follow_the_changed_block_and_average_one() -> None:
    weight, fraction = anchor_motion_token_weights(_video([6]), (5, 4, 4), FUTURE, floor=0.2, threshold=0.05)
    assert weight.shape == (5, 4, 4) and weight.dtype == torch.float32 and not weight.requires_grad
    active = weight[1:]
    torch.testing.assert_close(active.mean(), torch.tensor(1.0))
    # Source frame 6 lies in latent frame 2 (frames 5..8); one of 64 loss-bearing cells moves fully.
    raw = torch.full((4, 4, 4), 0.2)
    raw[1, 1, 2] = 1.0
    torch.testing.assert_close(active, raw / raw.mean())
    torch.testing.assert_close(fraction, torch.tensor(1 / 64))
    assert active.max() < 1 / 0.2
    # A small change scores proportionally below the threshold.
    small, _ = anchor_motion_token_weights(_video([6], value=-0.15), (5, 4, 4), FUTURE, floor=0.2, threshold=0.05)
    score = (0.05 / 2) / 0.05  # mean |change| in [0, 1] units over the block, then / threshold
    raw[1, 1, 2] = 0.2 + 0.8 * score
    torch.testing.assert_close(small[1:], raw / raw.mean())


def test_static_windows_conditioning_items_and_floor_one_are_uniform() -> None:
    for pixels, mask, floor in (
        (_video(), FUTURE, 0.2),
        (_video([3, 9]), torch.ones(5, 1, 1), 0.2),
        (_video([3, 9]), FUTURE, 1.0),
    ):
        weight, _ = anchor_motion_token_weights(pixels, (5, 4, 4), mask, floor=floor, threshold=0.05)
        assert torch.equal(weight, torch.ones(5, 4, 4))
    # A leading batch singleton is accepted; shapes that cannot encode to the latent grid are refused.
    weight, _ = anchor_motion_token_weights(_video([3])[None], (5, 4, 4), FUTURE, floor=0.2, threshold=0.05)
    assert weight.shape == (5, 4, 4)
    with pytest.raises(ValueError, match="do not encode"):
        anchor_motion_token_weights(_video([3]), (4, 4, 4), FUTURE, floor=0.2, threshold=0.05)
    with pytest.raises(ValueError, match="square-block"):
        anchor_motion_token_weights(_video([3]), (5, 3, 4), FUTURE, floor=0.2, threshold=0.05)
    for floor, threshold in ((0.0, 0.05), (1.5, 0.05), (0.2, 0.0)):
        with pytest.raises(ValueError):
            anchor_motion_token_weights(_video([3]), (5, 4, 4), FUTURE, floor=floor, threshold=threshold)


def test_token_weight_scales_the_flow_loss_and_none_is_bitwise() -> None:
    torch.manual_seed(0)
    pred = [torch.randn(1, 2, 5, 4, 4) for _ in range(2)]
    target = [torch.randn(1, 2, 5, 4, 4) for _ in range(2)]
    masks = [torch.ones(5, 1, 1), FUTURE]
    steps = torch.full((2, 1), 500.0)
    common = dict(
        timesteps=steps,
        has_valid_tokens=True,
        rectified_flow=RectifiedFlow(None),
        tensor_kwargs_fp32={"device": "cpu", "dtype": torch.float32},
        normalize_by_active=True,
    )
    base, _ = compute_flow_matching_loss(pred, target, masks, **common)
    plain, _ = compute_flow_matching_loss(pred, target, masks, token_weight=None, **common)
    ones, _ = compute_flow_matching_loss(pred, target, masks, token_weight=[None, torch.ones(5, 4, 4)], **common)
    assert torch.equal(base, plain) and torch.equal(base, ones)
    weight = torch.ones(5, 4, 4)
    weight[2, 1, 2] = 3.0
    weighted, _ = compute_flow_matching_loss(pred, target, masks, token_weight=[None, weight], **common)
    sqerr = (pred[1] - target[1]) ** 2
    extra = 2.0 * sqerr[..., 2, 1, 2].sum() / (4 * 2 * 4 * 4)
    torch.testing.assert_close(weighted, base + extra)
    with pytest.raises(ValueError, match="does not match"):
        compute_flow_matching_loss(pred, target, masks, token_weight=[None, torch.ones(5, 4, 3)], **common)


def _read(estimate_change: torch.Tensor, sigma: float = 0.5):
    """A read whose clean-latent estimate is the still latent plus ``estimate_change`` on its noised frames."""
    torch.manual_seed(1)
    still = torch.randn(2, 5, 4, 4)
    clean = still.clone()
    target = torch.randn(1, 2, 5, 4, 4)
    sigmas = sigma * (1.0 - FUTURE)  # [T, 1, 1], zero on the clean anchor frame
    # x0_hat = x0 - sigma * (pred - target)  =>  pred = target - change / sigma on noised frames.
    pred = target - estimate_change / sigma * (1.0 - FUTURE)
    return pred, target, clean, sigmas, still


def test_predicted_motion_raises_wrong_direction_cells_above_the_floor() -> None:
    gt, active = anchor_motion_scores(_video([6]), (5, 4, 4), FUTURE, threshold=0.05)
    change = torch.zeros(2, 5, 4, 4)
    change[:, 2, 3, 0] = 0.3  # the prediction moves cell (3, 0) of latent frame 2, static in the ground truth
    change[:, 3, 0, 0] = 0.05  # and slightly moves cell (0, 0) of frame 3: half the threshold
    pred, target, clean, sigmas, still = _read(change)
    predicted = predicted_motion_scores(pred.requires_grad_(), target, clean, sigmas, still, FUTURE, threshold=0.1)
    assert predicted.shape == (5, 4, 4) and not predicted.requires_grad
    expected = torch.zeros(5, 4, 4)
    expected[2, 3, 0], expected[3, 0, 0] = 1.0, 0.5
    torch.testing.assert_close(predicted, expected)
    union, fraction = motion_token_weights(torch.maximum(gt, predicted), active, floor=0.2)
    gt_only, _ = anchor_motion_token_weights(_video([6]), (5, 4, 4), FUTURE, floor=0.2, threshold=0.05)
    # Ground truth alone leaves the wrong-direction cell at the floor; the union scores it like the true motion.
    assert gt_only[2, 3, 0] == gt_only[1, 0, 0] < gt_only[2, 1, 2]
    assert union[2, 3, 0] == union[2, 1, 2] > union[1, 0, 0]
    torch.testing.assert_close(union[1:].mean(), torch.tensor(1.0))
    torch.testing.assert_close(fraction, torch.tensor(2.5 / 64))


def test_static_prediction_and_clean_frames_keep_the_ground_truth_weights() -> None:
    gt, active = anchor_motion_scores(_video([6]), (5, 4, 4), FUTURE, threshold=0.05)
    change = torch.zeros(2, 5, 4, 4)
    pred, target, clean, sigmas, still = _read(change)
    clean[:, 0] += 5.0  # a clean anchor frame never scores, whatever its latent
    predicted = predicted_motion_scores(pred, target, clean, sigmas, still, FUTURE, threshold=0.1)
    assert torch.equal(predicted, torch.zeros(5, 4, 4))
    union, _ = motion_token_weights(torch.maximum(gt, predicted), active, floor=0.2)
    gt_only, _ = anchor_motion_token_weights(_video([6]), (5, 4, 4), FUTURE, floor=0.2, threshold=0.05)
    assert torch.equal(union, gt_only)
    with pytest.raises(ValueError, match="must match"):
        predicted_motion_scores(pred, target, clean, sigmas, still[:, :4], FUTURE, threshold=0.1)
    with pytest.raises(ValueError, match="threshold"):
        predicted_motion_scores(pred, target, clean, sigmas, still, FUTURE, threshold=0.0)


# ------------------------------------------------------------------------------------- multiview slot geometry

# A small strip3 canvas at 4:3: three 64x48 cells, 16-px latent cells -> a 3x12 latent grid, 4 columns per slot.
H_PIX, W_PIX, BLOCK = 48, 192, 16
LATENT = (5, H_PIX // BLOCK, W_PIX // BLOCK)
STRIP_BOXES = [(0, 0, 4, 3), (4, 0, 4, 3), (8, 0, 4, 3)]


def _strip(tp0_frames=(), wrist_moves=False, black_slot=None) -> torch.Tensor:
    """17 frames of a static strip canvas [tp0 | tp1 | wrist]. In ``tp0_frames`` a 16x16 block of tp0 (latent cell
    (1, 1)) brightens; with ``wrist_moves`` the whole wrist view changes from frame 1 on (the camera rides on the
    arm); ``black_slot`` is blacked out in every frame (a dropped view or a missing camera)."""
    pixels = torch.full((3, 17, H_PIX, W_PIX), -0.2)
    for frame in tp0_frames:
        pixels[:, frame, 16:32, 16:32] = 1.0
    if wrist_moves:
        pixels[:, 1:, :, 128:] = 0.6
    if black_slot is not None:
        pixels[:, :, :, 64 * black_slot : 64 * (black_slot + 1)] = -1.0
    return pixels


def test_strip_1536x384_boxes_and_the_ambiguous_canvas() -> None:
    # The 3-slot 4:3 strip of 512x384 cells: a 1536x384 canvas, a 24x96 latent grid, 32 columns per slot.
    assert view_latent_boxes("strip", 3, "4x3", (384, 1536), (24, 96)) == [
        (0, 0, 32, 24),
        (32, 0, 32, 24),
        (64, 0, 32, 24),
    ]
    # The same canvas is also strip4 at 1:1, so the slot count and aspect must come from the dataset's knobs.
    assert view_latent_boxes("strip", 4, "square", (384, 1536), (24, 96)) == [
        (0, 0, 24, 24),
        (24, 0, 24, 24),
        (48, 0, 24, 24),
        (72, 0, 24, 24),
    ]
    for slots, aspect in ((3, "1:1"), (4, "4:3")):  # a stale slot count or aspect alone is caught
        with pytest.raises(ValueError, match="cells, not"):
            view_latent_boxes("strip", slots, aspect, (384, 1536), (24, 96))


def test_canvases_that_do_not_fit_the_layout_raise() -> None:
    for args, match in (
        (("strip", 3, "4:3", (384, 1536), (24, 48)), "square-block"),  # 16-px rows but 32-px columns
        (("strip", 3, "4:3", (384, 1040), (24, 65)), "does not split"),  # 1040 px is not 3 whole cells
        (("grid", 4, "1:1", (48, 48), (3, 3)), "not aligned"),  # 24-px cells cut through 16-px latent cells
        (("none", 3, "4:3", (384, 1536), (24, 96)), "multiview layout"),
        (("strip", 0, "4:3", (384, 1536), (24, 96)), "at least one"),
        (("grid", 3, "1:1", (512, 512), (32, 32)), "has 4 slots"),
        (("hero", 4, "4:3", (576, 512), (36, 32)), "has 3 slots"),
        (("strip", 3, "16:9", (384, 1536), (24, 96)), "cell_aspect"),
        (("diagonal", 3, "4:3", (384, 1536), (24, 96)), "multiview_layout"),
    ):
        with pytest.raises(ValueError, match=match):
            view_latent_boxes(*args)


def test_every_multiview_tier_matches_the_dataset_slots_and_tiles_its_canvas() -> None:
    """grid / hero / hero_wrist / strip2-4 at every cell size: the model-side boxes are the dataset's slot rects and
    tile the latent canvas exactly once."""
    tiers = view_tiling.multiview_tiers()
    checked = set()
    cells = [((1, 1), width) for width in range(128, 513, 32)] + [((4, 3), width) for width in (128, 256, 384, 512)]
    layouts = [("strip", 2), ("strip", 3), ("strip", 4), ("grid", 4), ("hero", 3), ("hero_wrist", 3)]
    for aspect, cell in cells:
        for layout, slots in layouts:
            key = view_tiling.tier_key(layout, cell, aspect, slots)
            if key not in tiers:
                continue
            ((width, height),) = tiers[key].values()
            rows, cols = height // BLOCK, width // BLOCK
            boxes = view_latent_boxes(layout, slots, f"{aspect[0]}:{aspect[1]}", (height, width), (rows, cols))
            assert [tuple(BLOCK * v for v in box) for box in boxes] == view_tiling.slot_pixel_rects(
                layout, cell, aspect, slots
            ), key
            cover = torch.zeros(rows, cols, dtype=torch.int32)
            for x, y, w, h in boxes:
                cover[y : y + h, x : x + w] += 1
            assert bool((cover == 1).all()), key
            checked.add(key)
    assert checked == set(tiers) and len(checked) > 90


# ------------------------------------------------------------------------------------ per-view normalization


def test_per_view_weights_average_one_in_every_view_and_in_the_item() -> None:
    pixels = _strip([6], wrist_moves=True)
    score, active = anchor_motion_scores(pixels, LATENT, FUTURE, threshold=0.05)
    boxes = view_latent_boxes("strip", 3, "4:3", (H_PIX, W_PIX), LATENT[1:])
    assert boxes == STRIP_BOXES
    empty = empty_views(pixels, boxes, BLOCK)
    assert empty == [False, False, False]
    weight, fractions, fraction = per_view_motion_token_weights(score, active, 0.2, boxes, empty)
    assert weight.shape == LATENT and weight.dtype == torch.float32 and not weight.requires_grad
    for x, y, w, h in boxes:  # every view averages one over its loss-bearing tokens ...
        torch.testing.assert_close(weight[1:, y : y + h, x : x + w].mean(), torch.tensor(1.0))
    torch.testing.assert_close(weight[1:].mean(), torch.tensor(1.0))  # ... so the item does too
    assert float(weight.max()) <= 1 / 0.2
    # tp0: one moving cell (latent frame 2, cell (1, 1)) of its 48 loss-bearing tokens, normalized inside tp0 alone.
    raw = torch.full((4, 3, 4), 0.2)
    raw[1, 1, 1] = 1.0
    torch.testing.assert_close(weight[1:, :, 0:4], raw / raw.mean())
    assert torch.equal(weight[:, :, 4:8], torch.ones(5, 3, 4))  # tp1 is static: exactly uniform
    torch.testing.assert_close(weight[1:, :, 8:12], torch.ones(4, 3, 4))  # the wrist moves everywhere
    torch.testing.assert_close(torch.stack(fractions), torch.tensor([1 / 48, 0.0, 1.0]))
    torch.testing.assert_close(fraction, torch.tensor(49 / 144))
    # Whole-canvas normalization would instead hand the moving wrist view most of the weight.
    whole, whole_fraction = motion_token_weights(score, active, 0.2)
    assert whole[1:, :, 8:12].mean() > 1.5 > 0.7 > whole[1:, :, 4:8].mean()
    torch.testing.assert_close(whole_fraction, fraction)


def test_static_and_black_views_get_exact_ones() -> None:
    pixels = _strip([6], black_slot=2)  # tp1 static, the wrist slot dropped
    score, active = anchor_motion_scores(pixels, LATENT, FUTURE, threshold=0.05)
    empty = empty_views(pixels, STRIP_BOXES, BLOCK)
    assert empty == [False, False, True]
    weight, fractions, fraction = per_view_motion_token_weights(score, active, 0.2, STRIP_BOXES, empty)
    assert torch.equal(weight[:, :, 4:12], torch.ones(5, 3, 8))
    torch.testing.assert_close(weight[1:].mean(), torch.tensor(1.0))
    assert float(fractions[1]) == 0.0 and torch.isnan(fractions[2])
    torch.testing.assert_close(fraction, torch.tensor(1 / 96))  # over the two live views only
    # Predicted motion leaking into (or hallucinated in) the black slot is never read there.
    leaked = score.clone()
    leaked[1:, :, 8:12] = 1.0
    leaked_weight, _, leaked_fraction = per_view_motion_token_weights(leaked, active, 0.2, STRIP_BOXES, empty)
    assert torch.equal(leaked_weight, weight) and torch.equal(leaked_fraction, fraction)
    # Every view black: exact ones, and no fraction.
    none_live, _, no_fraction = per_view_motion_token_weights(score, active, 0.2, STRIP_BOXES, [True] * 3)
    assert torch.equal(none_live, torch.ones(LATENT)) and torch.isnan(no_fraction)
    # Boxes must tile the latent canvas exactly once, with one empty flag each.
    for boxes in (
        [(0, 0, 4, 3), (4, 0, 4, 3)],
        [(0, 0, 8, 3), (4, 0, 8, 3)],
        [(0, 0, 4, 3), (4, 0, 4, 3), (8, 0, 8, 3)],
    ):
        with pytest.raises(ValueError, match="tile|outside"):
            per_view_motion_token_weights(score, active, 0.2, boxes, [False] * len(boxes))
    with pytest.raises(ValueError, match="empty flags"):
        per_view_motion_token_weights(score, active, 0.2, STRIP_BOXES, [False, False])


def test_black_detection_is_exact_on_the_model_pixel_path() -> None:
    frames = torch.zeros(1, 3, 17, H_PIX, W_PIX, dtype=torch.uint8)  # black canvas
    frames[..., :, 0:64] = 90  # slot 0 painted
    frames[0, 1, 9, 20, 70] = 1  # a single uint8-1 pixel in slot 1
    pixels = frames.to(torch.bfloat16) / 127.5 - 1.0  # OmniMoTModel._normalize_video_databatch_inplace
    assert float(pixels.min()) == -1.0 and float(pixels[0, 1, 9, 20, 70]) == -0.9921875
    assert empty_views(pixels, STRIP_BOXES, BLOCK) == [False, False, True]  # uint8 1 is not black
    assert empty_views(pixels[0], STRIP_BOXES, BLOCK) == [False, False, True]  # [C, T, H, W] as well
    with pytest.raises(ValueError, match="outside"):
        empty_views(pixels, [(8, 0, 8, 3)], BLOCK)


def test_union_with_a_static_prediction_keeps_the_per_view_ground_truth_weights() -> None:
    pixels = _strip([6], wrist_moves=True, black_slot=1)
    gt, active = anchor_motion_scores(pixels, LATENT, FUTURE, threshold=0.05)
    empty = empty_views(pixels, STRIP_BOXES, BLOCK)
    torch.manual_seed(2)
    still = torch.randn(4, *LATENT)
    target = torch.randn(1, 4, *LATENT)
    sigmas = 0.5 * (1.0 - FUTURE)
    # A prediction that matches the still-anchor latent everywhere (x0_hat == x0 == still) scores no motion.
    predicted = predicted_motion_scores(target.clone(), target, still.clone(), sigmas, still, FUTURE, threshold=0.4)
    assert torch.equal(predicted, torch.zeros(LATENT))
    union = per_view_motion_token_weights(torch.maximum(gt, predicted), active, 0.2, STRIP_BOXES, empty)
    gt_only = per_view_motion_token_weights(gt, active, 0.2, STRIP_BOXES, empty)
    assert torch.equal(union[0], gt_only[0]) and torch.equal(union[2], gt_only[2])


# --------------------------------------------------------------------------------------------- config checks


def test_config_defaults_and_validator_refusals() -> None:
    defaults = RectifiedFlowTrainingConfig()
    assert (defaults.video_motion_weight, defaults.video_motion_weight_floor) == ("none", 0.2)
    assert (defaults.video_motion_weight_threshold, defaults.video_motion_weight_pred_threshold) == (0.05, 0.4)
    assert (defaults.video_motion_weight_norm, defaults.video_motion_weight_view_layout) == ("item", "none")
    assert (defaults.video_motion_weight_view_slots, defaults.video_motion_weight_view_cell_aspect) == (0, "square")
    validate_video_motion_weight_config(defaults)
    validate_video_motion_weight_config(SimpleNamespace())  # a config without the fields reads their defaults
    strip_1536x384 = dict(
        video_motion_weight="anchor_pixel_diff_union_pred",
        video_motion_weight_norm="view",
        video_motion_weight_view_layout="strip",
        video_motion_weight_view_slots=3,
        video_motion_weight_view_cell_aspect="4x3",
    )
    validate_video_motion_weight_config(RectifiedFlowTrainingConfig(**strip_1536x384))
    validate_video_motion_weight_config(RectifiedFlowTrainingConfig(video_motion_weight="anchor_pixel_diff"))
    for layout, slots in (("grid", 4), ("hero", 3), ("hero_wrist", 3), ("strip", 2)):
        settings = {
            **strip_1536x384,
            "video_motion_weight_view_layout": layout,
            "video_motion_weight_view_slots": slots,
        }
        validate_video_motion_weight_config(RectifiedFlowTrainingConfig(**settings))
    # The geometry is unused while the weights are off.
    validate_video_motion_weight_config(RectifiedFlowTrainingConfig(video_motion_weight_norm="view"))
    for bad in (
        dict(video_motion_weight="pixel"),
        dict(video_motion_weight_floor=0.0),
        dict(video_motion_weight_floor=1.5),
        dict(video_motion_weight_threshold=0.0),
        dict(video_motion_weight_pred_threshold=-1.0),
        dict(video_motion_weight_norm="canvas"),
        {**strip_1536x384, "video_motion_weight_view_layout": "none"},
        {**strip_1536x384, "video_motion_weight_view_layout": "diagonal"},
        {**strip_1536x384, "video_motion_weight_view_slots": 0},
        {**strip_1536x384, "video_motion_weight_view_layout": "grid"},  # grid has 4 slots, not 3
        {**strip_1536x384, "video_motion_weight_view_cell_aspect": "16:9"},
    ):
        with pytest.raises(ValueError):
            validate_video_motion_weight_config(RectifiedFlowTrainingConfig(**bad))
