# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Evaluation-side multi-camera tiling: canvases byte-identical to a ``GripperheadFDMDataset`` training item.

Evaluation scripts (offline rollouts, a policy-evaluation server) read raw camera frames themselves. This module tiles
them through the training code itself -- :meth:`GripperheadFDMDataset.multiview_eval_tiler`, a composition-only
dataset instance -- with the deterministic eval plan: canonical slots ``tp0 | tp1 | wrist``, fixed crop anchors
(third-person 0.5, wrist ``wrist_crop_y``), no shuffle / dropout / crop jitter / photometric jitter. On top of that:

* ``drop_roles``: roles blacked out in EVERY item (training's view dropout; the slots stay where they are);
* ``tp0_camera``: show one named camera directory as ``tp0`` and nothing else (requires dropping every other role),
  e.g. evaluate a single-camera benchmark on the multi-camera canvas.

Typical use (shipped strip recipe: three 512x384 cells -> a 1536x384 canvas)::

    mv = build_multiview_eval(drop_roles=("tp1", "wrist"), tp0_camera="agentview_rgb")
    canvas, plan, src_hw = compose_multiview_episode(mv, leaf)        # (3, T, 384, 1536) uint8
    # calibration dir of the same episode, with the SAME plan (as in training):
    main, _ = load_multiview_dir(mv, calib_dir, plan)
    calib_canvas = tile_multiview(mv, calib_dir, plan, main, frame_indices)
    release_multiview(mv)

For raw frames that are not on disk (a live simulator), use :func:`tile_frames`.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import torch

from cosmos_framework.data.vfm.action import view_tiling
from cosmos_framework.data.vfm.action.datasets.gripperhead_fdm_dataset import GripperheadFDMDataset


@dataclass(frozen=True)
class MultiviewEval:
    """A resolved multi-camera eval setup: the training tiler plus the geometry the eval reports."""

    layout: str
    cell_w: int
    cell_aspect: tuple[int, int]
    wrist_crop_y: float
    max_third_person: int
    n_slots: int
    tier: str
    canvas_wh: tuple[int, int]  # (W, H)
    rects: tuple[tuple[int, int, int, int], ...]  # slot rects (x0, y0, w, h) in pixels, slot order
    expected_roles: tuple[str, ...]
    tiler: Any  # GripperheadFDMDataset (composition-only)
    drop_roles: tuple[str, ...] = ()  # blacked out in EVERY item (training's view dropout)
    tp0_camera: str = ""  # the camera dir shown as tp0 (every other role dropped); "" = canonical roles

    def describe(self) -> dict:
        return {
            "layout": self.layout,
            "tier": self.tier,
            "canvas_wh": list(self.canvas_wh),
            "cell_width": self.cell_w,
            "cell_aspect": f"{self.cell_aspect[0]}x{self.cell_aspect[1]}",
            "wrist_crop_y": self.wrist_crop_y,
            "max_third_person": self.max_third_person,
            "slot_rects_xywh": [list(r) for r in self.rects],
            "expected_roles": list(self.expected_roles),
            **({"drop_roles": list(self.drop_roles)} if self.drop_roles else {}),
            **({"tp0_camera": self.tp0_camera} if self.tp0_camera else {}),
        }

    def slot_rect(self, role: str, plan: dict) -> Optional[tuple[int, int, int, int]]:
        """Pixel rect ``(x0, y0, w, h)`` of ``role`` in ``plan`` (None when the role has no slot)."""
        for rect, r in zip(self.rects, plan["slots"]):
            if r == role:
                return rect
        return None


def expected_roles(n_slots: int, max_third_person: int) -> tuple[str, ...]:
    """Roles the canonical plan shows for a leaf that has every camera: the first min(max_tp, free slots)
    third-person cameras + the wrist (view_tiling.plan_slots with rng=None)."""
    n_tp = max(0, min(int(max_third_person), int(n_slots) - 1))
    return tuple(view_tiling.tp_role(k) for k in range(n_tp)) + (view_tiling.WRIST_ROLE,)


def parse_drop_roles(value: str | Sequence[str], expected: tuple[str, ...]) -> tuple[str, ...]:
    """Roles to drop (comma-separated string or sequence) -> roles in canonical order; each must be one the
    canonical plan shows, and at least one shown role must remain."""
    items = str(value or "").split(",") if isinstance(value, str) else list(value or ())
    roles = [str(r).strip() for r in items if str(r).strip()]
    bad = [r for r in roles if r not in expected]
    if bad:
        raise ValueError(f"drop_roles: unknown role(s) {bad}; the canvas shows {list(expected)}")
    if roles and set(roles) >= set(expected):
        raise ValueError(f"drop_roles {roles} drops every shown camera {list(expected)}")
    return tuple(r for r in expected if r in roles)


def pin_tp0_camera(tiler: Any, camera: str) -> None:
    """Make THIS eval tiler (composition-only, never a training dataset) resolve a directory's cameras as
    ``{tp0: <d>/<camera>/video.mp4}`` and nothing else, so the episode leaf, its calibration dir and the canvas all
    use that one camera. A directory without the camera resolves to no roles: the tiler raises 'no main camera'."""

    def _view_roles(d: str) -> dict[str, str]:
        p = os.path.join(d, camera, "video.mp4")
        return {view_tiling.tp_role(0): p} if os.path.isfile(p) else {}

    tiler._view_roles = _view_roles  # instance attribute: shadows the class method for this tiler only


def build_multiview_eval(
    *,
    layout: str = "strip",
    cell_size: int = 512,
    cell_aspect: str = "4x3",
    wrist_crop_y: float = 1.0,
    max_third_person: int = 2,
    base_resolution: int | str = 512,
    calib_dirname: str = "calibration",
    drop_roles: str | Sequence[str] = (),
    tp0_camera: str = "",
) -> MultiviewEval:
    """The eval tiler for a training run's multiview settings (defaults: the shipped strip recipe).

    ``cell_size=0`` resolves like the dataset factory (``base_resolution`` for strip / grid). ``tp0_camera`` shows
    that camera directory only and therefore requires ``drop_roles`` to contain every other shown role."""
    tiler = GripperheadFDMDataset.multiview_eval_tiler(
        layout=layout,
        cell_size=cell_size,
        cell_aspect=cell_aspect,
        wrist_crop_y=wrist_crop_y,
        max_third_person=max_third_person,
        base_resolution=base_resolution,
        calib_dirname=calib_dirname,
    )
    tier = view_tiling.tier_key(
        tiler.multiview_layout, tiler._mv_cell_w, tiler.multiview_cell_aspect, tiler._mv_num_slots
    )
    from cosmos_framework.data.vfm.utils import VIDEO_RES_SIZE_INFO

    if tier not in VIDEO_RES_SIZE_INFO:  # the dataset factory refuses the same configurations
        raise ValueError(
            f"multiview tier {tier!r} (layout={tiler.multiview_layout}, cell={tiler._mv_cell_w}, "
            f"aspect={tiler.multiview_cell_aspect[0]}:{tiler.multiview_cell_aspect[1]}) is not a supported "
            f"size; available: {sorted(k for k in VIDEO_RES_SIZE_INFO if k.startswith('mv_'))}"
        )
    mv = MultiviewEval(
        layout=tiler.multiview_layout,
        cell_w=tiler._mv_cell_w,
        cell_aspect=tuple(tiler.multiview_cell_aspect),
        wrist_crop_y=tiler.multiview_wrist_crop_y,
        max_third_person=tiler.multiview_max_third_person,
        n_slots=tiler._mv_num_slots,
        tier=tier,
        canvas_wh=tuple(tiler._mv_canvas_wh),
        rects=tuple(tuple(r) for r in tiler._mv_rects),
        expected_roles=expected_roles(tiler._mv_num_slots, tiler.multiview_max_third_person),
        tiler=tiler,
    )
    drop = parse_drop_roles(drop_roles, mv.expected_roles)
    if drop:
        mv = dataclasses.replace(mv, drop_roles=drop)
    tp0_camera = str(tp0_camera or "").strip()
    if tp0_camera:
        others = [r for r in mv.expected_roles if r != view_tiling.tp_role(0)]
        if os.sep in tp0_camera or tp0_camera in (".", ".."):
            raise ValueError(f"tp0_camera must be a camera dir name, got {tp0_camera!r}")
        if set(others) - set(drop):
            raise ValueError(
                f"tp0_camera={tp0_camera} shows that camera ONLY: also drop {sorted(set(others) - set(drop))}"
            )
        pin_tp0_camera(mv.tiler, tp0_camera)
        mv = dataclasses.replace(mv, tp0_camera=tp0_camera)
    return mv


def episode_plan(mv: MultiviewEval, leaf: str) -> dict:
    """The eval slot assignment of an episode leaf: canonical order, fixed crop anchors -- what the training
    dataset draws at ``is_train=False``. Calibration items reuse it, exactly as in training. ``mv.drop_roles`` go
    into the plan's ``dropped`` set (black in every item; the slots stay where they are)."""
    plan = mv.tiler._multiview_plan(leaf, None)
    if mv.drop_roles:
        dropped = frozenset(r for r in plan["slots"] if r is not None and r in mv.drop_roles)
        if not [r for r in plan["slots"] if r is not None and r not in dropped]:
            raise ValueError(f"drop_roles {list(mv.drop_roles)} leaves no camera shown in {leaf} (slots {plan['slots']})")
        plan = {**plan, "dropped": dropped}
    return plan


def multiview_roles(mv: MultiviewEval, d: str) -> dict[str, str]:
    """``d``'s camera videos by role; raises when any role the canonical plan shows is missing. With ``tp0_camera``
    only tp0 is required: every other role is dropped (black either way, as when training drops or lacks a camera)."""
    roles = mv.tiler._view_roles(d)
    missing = [r for r in mv.expected_roles if r not in roles and not (mv.tp0_camera and r in mv.drop_roles)]
    if missing:
        cams = sorted(
            n for n in (os.listdir(d) if os.path.isdir(d) else []) if os.path.isfile(os.path.join(d, n, "video.mp4"))
        )
        raise FileNotFoundError(
            f"multiview {mv.layout}: {d} lacks camera role(s) {missing} "
            f"(needs {list(mv.expected_roles)}; camera dirs present: {cams})"
        )
    return roles


def main_camera_name(mv: MultiviewEval, d: str) -> Optional[str]:
    """Dir name of ``d``'s tp0 camera (e.g. ``agentview_rgb``), or None."""
    p = mv.tiler._view_roles(d).get(view_tiling.tp_role(0))
    return os.path.basename(os.path.dirname(p)) if p else None


def load_multiview_dir(mv: MultiviewEval, d: str, plan: dict) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """Decode ``d``'s main camera and cache its shown side cameras in the tiler; check every shown camera has the main
    camera's length (training skips such a sample). Returns ``(main_frames, {role: source (H, W)})``. Starts a fresh
    side-camera cache, so whatever an earlier (possibly failed) directory decoded is dropped first."""
    release_multiview(mv)
    roles = multiview_roles(mv, d)
    tiler = mv.tiler
    main = tiler._read_video(roles[view_tiling.tp_role(0)])
    src_hw = {view_tiling.tp_role(0): tuple(int(x) for x in main.shape[1:3])}
    for role in plan["slots"]:
        if role is None or role == view_tiling.tp_role(0) or role in plan["dropped"]:
            continue
        frames = tiler._side_view_frames(roles[role])
        if len(frames) != len(main):
            raise ValueError(
                f"camera {role} has {len(frames)} frames but the main camera has {len(main)}: {roles[role]}"
            )
        src_hw[role] = tuple(int(x) for x in frames.shape[1:3])
    return main, src_hw


def tile_multiview(
    mv: MultiviewEval, d: str, plan: dict, main_frames: np.ndarray, indices: Sequence[int], chunk: int = 64
) -> torch.Tensor:
    """``d``'s cameras at ``indices`` tiled with ``plan`` -> (C, L, H, W) uint8, via the training
    ``_frames_to_item`` (so the float -> uint8 truncation is the training one). Per-frame, so chunking changes
    nothing."""
    tiler = mv.tiler
    tiler._cur_mv = plan
    idx = [int(i) for i in indices]
    step = max(1, int(chunk))
    parts = [tiler._frames_to_item(main_frames, idx[i : i + step], leaf=d) for i in range(0, len(idx), step)]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


def release_multiview(mv: MultiviewEval) -> None:
    """Drop the decoded side cameras (they are cached per directory while a canvas is built)."""
    mv.tiler._mv_frames = None


def compose_multiview_episode(mv: MultiviewEval, leaf: str, chunk: int = 64) -> tuple[torch.Tensor, dict, dict]:
    """Whole-episode canvas ``(C, T, H, W) uint8`` + the plan + each shown role's source (H, W)."""
    plan = episode_plan(mv, leaf)
    try:
        main, src_hw = load_multiview_dir(mv, leaf, plan)
        canvas = tile_multiview(mv, leaf, plan, main, list(range(len(main))), chunk=chunk)
    finally:
        release_multiview(mv)
    return canvas, plan, src_hw


_MEMORY_DIR = "<in-memory frames>"


def tile_frames(
    mv: MultiviewEval, frames_by_role: dict[str, np.ndarray], indices: Optional[Sequence[int]] = None
) -> tuple[torch.Tensor, dict]:
    """Tile in-memory camera frames (e.g. a live simulator) exactly like files on disk.

    ``frames_by_role``: role (``tp0``, ``tp1``, ..., ``wrist``) -> (T, H, W, 3) uint8 frames; ``tp0`` is required,
    other missing roles are black. ``indices`` defaults to every frame. Returns ``(canvas (C, L, H, W) uint8, plan)``
    with the deterministic eval plan (and ``mv.drop_roles``); with ``mv.tp0_camera`` only ``tp0`` is used."""
    tp0 = view_tiling.tp_role(0)
    if tp0 not in frames_by_role:
        raise ValueError(f"frames_by_role needs the main camera {tp0!r}, got {sorted(frames_by_role)}")
    if mv.tp0_camera:
        frames_by_role = {tp0: frames_by_role[tp0]}
    paths = {role: f"{_MEMORY_DIR}/{role}" for role in frames_by_role}
    tiler = mv.tiler
    pinned = tiler.__dict__.get("_view_roles")
    tiler._view_roles = lambda d: dict(paths)
    try:
        plan = episode_plan(mv, _MEMORY_DIR)
        main = np.asarray(frames_by_role[tp0])
        tiler._mv_frames = {paths[r]: np.asarray(f) for r, f in frames_by_role.items() if r != tp0}
        idx = list(range(len(main))) if indices is None else [int(i) for i in indices]
        canvas = tile_multiview(mv, _MEMORY_DIR, plan, main, idx)
    finally:
        release_multiview(mv)
        if pinned is None:
            del tiler._view_roles
        else:
            tiler._view_roles = pinned
    return canvas, plan
