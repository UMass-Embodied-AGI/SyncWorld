# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Per-token video loss weights from the ground-truth motion of a window (opt-in).

The "window" is the generated vision item of each sample (its last item; ``OmniMoTModel._video_motion_prepare``),
and one training step's forward pass is one "read" of it.

Most of a window's video flow loss comes from static background texture, so the action-dependent part (where the
commanded motion appears) is a small, noisy share of the gradient. ``anchor_pixel_diff`` up-weights the latent
tokens whose ground-truth pixels change relative to the window's anchor frame.

Pixels, not latents: the causal video VAE encodes the anchor alone in latent frame 0 and four frames in every later
latent, so a latent difference to the anchor is not zero on static content. Per latent frame j >= 1 (source frames
4j-3 .. 4j), each latent cell takes the largest, over those frames, of the mean absolute pixel change to the anchor
inside its spatial block (channels averaged, pixels in [0, 1] units). The motion score s = clamp(m / threshold, 0, 1);
the weight floor + (1 - floor) * s is divided by its mean over the window's loss-bearing tokens, so the weights average
one (the loss scale is unchanged) and stay below 1 / floor. A window without motion, or without loss-bearing frames,
gets uniform weights. Weights are detached ground-truth functions: they draw no random numbers and carry no gradient.

``anchor_pixel_diff_union_pred`` also up-weights where the prediction moves. Ground-truth motion alone leaves a
wrong-direction prediction cheap: the arm reaching where the ground truth stays still lands on background tokens at
the floor weight. Each read's clean-latent estimate ``x0_hat = x0 - sigma * (v_pred - v)`` (rectified flow
``x_t = sigma * eps + (1 - sigma) * x0``, ``v = eps - x0``) is compared with the window's latent with its anchor held
still (``s``, the causal VAE's drift on a still video; ``OmniMoTModel._video_motion_prepare``). Its cell score
``clamp(mean_c |x0_hat - s| / pred_threshold, 0, 1)`` is combined with the ground-truth score by an elementwise
maximum before the same floor and normalization. The weights stay detached functions of the prediction: the loss
still compares with the ground truth only, and no gradient flows through the weights, so a read cannot lower its own
weights by predicting less motion.

Per-view normalization (``video_motion_weight_norm="view"``). A multiview canvas tiles several cameras into one
frame, and a wrist camera that moves with the arm changes nearly every pixel. Normalized over the whole canvas, the
wrist slot would take most of the weight and push the third-person views below one. Under "view" each slot is
normalized on its own: every live view averages one over its loss-bearing tokens, so the views keep the loss shares
they have without weights and weight moves only inside a view. A black slot (a dropped view, a missing camera, the
grid's unused cell: exactly -1.0 in every pixel) keeps weight exactly one, and any predicted motion inside it is
ignored. The slot boxes come from the dataset's own tiling geometry (``data/vfm/action/view_tiling.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

VIDEO_MOTION_WEIGHTS = ("none", "anchor_pixel_diff", "anchor_pixel_diff_union_pred")
UNION_PREDICTED_MOTION = "anchor_pixel_diff_union_pred"
# "item" normalizes over the whole canvas; "view" normalizes each multiview slot on its own.
VIDEO_MOTION_NORMS = ("item", "view")
# Pixels at or below this are black. An empty multiview slot is uint8 0, which the model maps to exactly -1.0
# (``/ 127.5 - 1``, exact in bf16 too); uint8 1 maps to -0.9921875 and is not empty.
EMPTY_PIXEL_MAX = -1.0 + 0.5 / 127.5


@torch.no_grad()
def anchor_motion_token_weights(
    pixels: torch.Tensor,
    latent_shape: tuple[int, int, int],
    condition_mask: torch.Tensor,
    floor: float,
    threshold: float,
    temporal_compression: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weights ``[T, H, W]`` for one vision item and its soft moving-token fraction over loss-bearing tokens.

    ``pixels`` is the item's video in [-1, 1], ``[C, T_pix, H_pix, W_pix]`` or with a leading singleton batch;
    ``latent_shape`` its latent ``(T, H, W)``; ``condition_mask`` ``[T, 1, 1]`` with 1 on clean frames.
    """
    _check_floor(floor)
    score, active = anchor_motion_scores(pixels, latent_shape, condition_mask, threshold, temporal_compression)
    return motion_token_weights(score, active, floor)


@torch.no_grad()
def anchor_motion_scores(
    pixels: torch.Tensor,
    latent_shape: tuple[int, int, int],
    condition_mask: torch.Tensor,
    threshold: float,
    temporal_compression: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ground-truth motion scores ``[T, H, W]`` in [0, 1] and the loss-bearing token mask of one vision item."""
    if not threshold > 0.0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    frames, height, width = (int(size) for size in latent_shape)
    if pixels.ndim == 5:
        if pixels.shape[0] != 1:
            raise ValueError(f"Expected one video item, got batch {pixels.shape[0]}")
        pixels = pixels[0]
    if pixels.ndim != 4:
        raise ValueError(f"Expected [C, T, H, W] pixels, got {tuple(pixels.shape)}")
    source_frames = pixels.shape[1]
    if source_frames != temporal_compression * (frames - 1) + 1:
        raise ValueError(f"{source_frames} source frames do not encode to {frames} latent frames")
    if pixels.shape[2] % height or pixels.shape[3] % width or pixels.shape[2] // height != pixels.shape[3] // width:
        raise ValueError(f"Pixels {tuple(pixels.shape[2:])} are not a square-block multiple of {(height, width)}")
    active = _active_tokens(condition_mask, (frames, height, width), pixels.device)
    if frames < 2 or not bool(active.any()):
        return torch.zeros(frames, height, width, dtype=torch.float32, device=pixels.device), active
    block = pixels.shape[2] // height
    # Mean absolute change to the anchor in [0, 1] pixel units, channels averaged: [T_pix, H, W] -> cells.
    change = (pixels.float() - pixels[:, :1].float()).abs().mean(dim=0) / 2.0
    cells = F.avg_pool2d(change[:, None], kernel_size=block)[:, 0]  # [T_pix, H, W]
    later = cells[1:].reshape(frames - 1, temporal_compression, height, width).amax(dim=1)
    motion = torch.cat([torch.zeros_like(later[:1]), later])  # latent frame 0 is the anchor
    return (motion / threshold).clamp(0.0, 1.0), active


@torch.no_grad()
def predicted_motion_scores(
    pred: torch.Tensor,
    target: torch.Tensor,
    clean: torch.Tensor,
    sigma: torch.Tensor,
    still: torch.Tensor,
    condition_mask: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Scores ``[T, H, W]`` in [0, 1] of where one read's clean-latent estimate departs from the still anchor.

    ``pred``/``target`` are the item's predicted and target velocities, ``clean`` its clean latent and ``still`` the
    same window encoded with its anchor held still, all ``[C, T, H, W]`` up to leading singletons; ``sigma`` its noise
    levels broadcastable to ``[T, H, W]`` (zero on clean frames, where the estimate is the clean latent itself).
    Clean frames score zero: they carry no loss.
    """
    if not threshold > 0.0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    shape = tuple(clean.shape[-4:])
    if len(shape) != 4 or any(tuple(x.shape[-4:]) != shape for x in (pred, target, still)):
        raise ValueError(f"pred, target and still latents must match the clean latent {shape}")
    pred, target, clean, still = (x.detach().float().reshape(shape) for x in (pred, target, clean, still))
    estimate = clean - sigma.detach().float().reshape(-1, 1, 1) * (pred - target)
    score = ((estimate - still).abs().mean(dim=0) / threshold).clamp(0.0, 1.0)
    return score * _active_tokens(condition_mask, shape[1:], score.device)


@torch.no_grad()
def motion_token_weights(score: torch.Tensor, active: torch.Tensor, floor: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``floor + (1 - floor) * score`` normalized to mean one over loss-bearing tokens, and the soft moving fraction.

    Without loss-bearing tokens, without motion, or at floor 1 the weights are exactly uniform.
    """
    _check_floor(floor)
    ones = torch.ones_like(score, dtype=torch.float32)
    if score.shape[0] < 2 or not bool(active.any()):
        return ones, torch.zeros((), dtype=torch.float32, device=score.device)
    weight = floor + (1.0 - floor) * score
    count = active.sum()
    fraction = (score * active).sum() / count
    if floor == 1.0 or not bool((score * active).any()):
        return ones, fraction  # exactly uniform, not floor / mean(floor) up to rounding
    mean = (weight * active).sum() / count
    return weight / mean, fraction  # floor > 0 keeps the mean positive


def _check_floor(floor: float) -> None:
    if not 0.0 < floor <= 1.0:
        raise ValueError(f"floor must be in (0, 1], got {floor}")


def _active_tokens(condition_mask: torch.Tensor, shape: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    frames = int(shape[0])
    return (1.0 - condition_mask.float().reshape(frames, 1, 1).to(device)).expand(*shape)


# ----------------------------------------------------------------------------------------------------- multiview


def view_latent_boxes(
    layout: str,
    n_slots: int,
    cell_aspect: str,
    pixel_hw: Sequence[int],
    latent_hw: Sequence[int],
) -> list[tuple[int, int, int, int]]:
    """Multiview slot boxes ``(x, y, w, h)`` in latent cells, in slot order, for one item's canvas.

    ``layout`` / ``n_slots`` / ``cell_aspect`` must be what the dataset tiled with (its multiview settings
    through ``view_tiling``'s parsers). The unit rects of ``view_tiling.layout_slots`` are scaled to the item's
    own pixel canvas ``pixel_hw`` (``latent_hw`` is its latent grid). This raises unless the canvas splits into whole
    unit cells of that aspect, the latent cell is a square pixel block, and every slot edge falls on a latent cell.
    The canvas alone cannot tell the slots apart: 1536x384 is both strip3 at 4:3 and strip4 at 1:1.
    """
    from cosmos_framework.data.vfm.action import view_tiling  # stdlib-only geometry shared with the dataset

    name = view_tiling.parse_layout(layout)
    if name == "none":
        raise ValueError("Per-view motion weights need a multiview layout, got 'none'")
    slots = int(n_slots)
    if slots < 1:
        raise ValueError(f"Per-view motion weights need at least one view slot, got {n_slots}")
    aspect_w, aspect_h = view_tiling.parse_cell_aspect(cell_aspect)
    units = view_tiling.layout_slots(name, slots)
    if len(units) != slots:
        raise ValueError(f"Layout {name!r} has {len(units)} slots, not {slots}")
    units_w = max(x + w for x, _, w, _ in units)
    units_h = max(y + h for _, y, _, h in units)
    height, width = (int(size) for size in pixel_hw)
    rows, cols = (int(size) for size in latent_hw)
    if rows < 1 or cols < 1 or height % rows or width % cols or height // rows != width // cols:
        raise ValueError(f"Pixels {(height, width)} are not a square-block multiple of the latent {(rows, cols)}")
    block = height // rows
    if width % units_w or height % units_h:
        raise ValueError(
            f"A {width}x{height} canvas does not split into the {units_w}x{units_h} unit cells of {name} "
            f"with {slots} slots"
        )
    cell_w, cell_h = width // units_w, height // units_h
    if cell_w * aspect_h != cell_h * aspect_w:
        raise ValueError(
            f"{name} with {slots} slots on a {width}x{height} canvas gives {cell_w}x{cell_h} cells, not "
            f"{aspect_w}:{aspect_h} (stale layout, slot count or cell aspect?)"
        )
    boxes = []
    for x, y, w, h in units:
        rect = (x * cell_w, y * cell_h, w * cell_w, h * cell_h)
        if any(edge % block for edge in rect):
            raise ValueError(f"Slot {rect} (x, y, w, h px) is not aligned to the {block}-px latent cells")
        boxes.append((rect[0] // block, rect[1] // block, rect[2] // block, rect[3] // block))
    return boxes


@torch.no_grad()
def empty_views(pixels: torch.Tensor, boxes: Sequence[tuple[int, int, int, int]], block: int) -> list[bool]:
    """Per box ``(x, y, w, h)`` in latent cells: whether the slot is black in every pixel of every frame.

    ``pixels`` is the item's video in [-1, 1], ``[C, T, H, W]`` or with a leading singleton batch, and ``block`` the
    pixel size of one latent cell. Black means at most ``EMPTY_PIXEL_MAX`` (uint8 0): a dropped view, a missing
    camera, or grid's unused cell. Photometric jitter touches painted tiles only, so a black slot stays exact.
    """
    if pixels.ndim == 5:
        if pixels.shape[0] != 1:
            raise ValueError(f"Expected one video item, got batch {pixels.shape[0]}")
        pixels = pixels[0]
    if pixels.ndim != 4:
        raise ValueError(f"Expected [C, T, H, W] pixels, got {tuple(pixels.shape)}")
    block = int(block)
    flags = []
    for x, y, w, h in boxes:
        tile = pixels[..., y * block : (y + h) * block, x * block : (x + w) * block]
        if tuple(tile.shape[-2:]) != (h * block, w * block):
            raise ValueError(f"View box {(x, y, w, h)} lies outside the {tuple(pixels.shape[-2:])} pixel canvas")
        flags.append(bool((tile.float() <= EMPTY_PIXEL_MAX).all()))
    return flags


@torch.no_grad()
def per_view_motion_token_weights(
    score: torch.Tensor,
    active: torch.Tensor,
    floor: float,
    boxes: Sequence[tuple[int, int, int, int]],
    empty: Sequence[bool],
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """``motion_token_weights`` on each view's box separately; an empty view gets exact ones.

    ``score``/``active`` are ``[T, H, W]``; ``boxes`` ``(x, y, w, h)`` in latent cells must tile ``[H, W]`` exactly
    once. Each live view averages one over its loss-bearing tokens (so the item does too) and stays at or below
    ``1 / floor``. Each view's loss share is therefore the same as without weights. An empty view's score is never
    read, so predicted motion that leaks into a black slot cannot be normalized up there.

    Returns the weights, each view's soft moving fraction (NaN for an empty view), and the fraction over the live
    views' loss-bearing tokens together (NaN when every view is empty).
    """
    _check_floor(floor)
    if score.ndim != 3 or tuple(active.shape) != tuple(score.shape):
        raise ValueError(f"Expected [T, H, W] score and active, got {tuple(score.shape)} and {tuple(active.shape)}")
    if len(boxes) != len(empty):
        raise ValueError(f"{len(boxes)} view boxes but {len(empty)} empty flags")
    _check_view_tiling(boxes, tuple(score.shape[-2:]))
    weight = torch.ones_like(score, dtype=torch.float32)
    nan = torch.full((), float("nan"), dtype=torch.float32, device=score.device)
    fractions: list[torch.Tensor] = []
    moving = torch.zeros((), dtype=torch.float32, device=score.device)
    count = torch.zeros((), dtype=torch.float32, device=score.device)
    for (x, y, w, h), is_empty in zip(boxes, empty):
        if is_empty:
            fractions.append(nan)
            continue
        box = (slice(None), slice(y, y + h), slice(x, x + w))
        view_weight, view_fraction = motion_token_weights(score[box], active[box], floor)
        weight[box] = view_weight
        fractions.append(view_fraction)
        moving = moving + (score[box].float() * active[box]).sum()
        count = count + active[box].float().sum()
    fraction = nan if all(empty) else moving / count.clamp(min=1.0)
    return weight, fractions, fraction


def validate_video_motion_weight_config(rf_cfg: Any) -> None:
    """Refuse an unusable ``video_motion_weight*`` setting on a ``RectifiedFlowTrainingConfig`` before training.

    Always checked (the defaults pass): the mode, a floor in (0, 1], positive thresholds and the norm. Only with the
    weights on and ``norm="view"``: a multiview layout, a slot count that fits it, and a parseable cell aspect. The
    per-item canvas check (``view_latent_boxes``) still runs on every weighted item. Fields missing from the
    config read as their defaults.
    """
    mode = str(getattr(rf_cfg, "video_motion_weight", "none"))
    if mode not in VIDEO_MOTION_WEIGHTS:
        raise ValueError(f"video_motion_weight must be one of {VIDEO_MOTION_WEIGHTS}, got {mode!r}")
    _check_floor(float(getattr(rf_cfg, "video_motion_weight_floor", 0.2)))
    for name, default in (("video_motion_weight_threshold", 0.05), ("video_motion_weight_pred_threshold", 0.4)):
        value = float(getattr(rf_cfg, name, default))
        if not value > 0.0:
            raise ValueError(f"{name} must be positive, got {value}")
    norm = str(getattr(rf_cfg, "video_motion_weight_norm", "item"))
    if norm not in VIDEO_MOTION_NORMS:
        raise ValueError(f"video_motion_weight_norm must be one of {VIDEO_MOTION_NORMS}, got {norm!r}")
    if mode == "none" or norm != "view":
        return
    from cosmos_framework.data.vfm.action import view_tiling  # stdlib-only geometry shared with the dataset

    layout = view_tiling.parse_layout(getattr(rf_cfg, "video_motion_weight_view_layout", "none"))
    if layout == "none":
        raise ValueError(
            "video_motion_weight_norm='view' needs video_motion_weight_view_layout (the dataset's "
            "multiview layout), got 'none'"
        )
    slots = int(getattr(rf_cfg, "video_motion_weight_view_slots", 0))
    if slots < 1:
        raise ValueError(f"video_motion_weight_view_slots must be >= 1 for norm='view', got {slots}")
    if layout != "strip" and slots != view_tiling.num_slots(layout, 0):
        raise ValueError(
            f"video_motion_weight_view_slots={slots} does not fit layout {layout!r} "
            f"({view_tiling.num_slots(layout, 0)} slots)"
        )
    view_tiling.parse_cell_aspect(getattr(rf_cfg, "video_motion_weight_view_cell_aspect", "square"))


def _check_view_tiling(boxes: Sequence[tuple[int, int, int, int]], latent_hw: tuple[int, int]) -> None:
    rows, cols = (int(size) for size in latent_hw)
    cover = torch.zeros(rows, cols, dtype=torch.int32)  # host-side: no device sync
    for x, y, w, h in boxes:
        if x < 0 or y < 0 or w < 1 or h < 1 or x + w > cols or y + h > rows:
            raise ValueError(f"View box {(x, y, w, h)} lies outside the {rows}x{cols} latent canvas")
        cover[y : y + h, x : x + w] += 1
    if not bool((cover == 1).all()):
        raise ValueError(f"View boxes {list(boxes)} do not tile the {rows}x{cols} latent canvas exactly once")
