# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Camera layout of the multi-camera SyncWorld checkpoints (``mv_strip3_512_4x3``) and the server's frame helpers.

Three cameras side by side in canonical order ``tp0 | tp1 | wrist``, each in a 512x384 cell, canvas 1536x384. The
canvas is built by the training tiler, ``cosmos_framework.data.vfm.action.multiview_eval`` with the shipped strip
recipe and its evaluation plan: no shuffle, no view dropout, no crop or photometric jitter; every camera is cropped to
its cell's 4:3 aspect (a too-tall wrist view keeps its bottom rows) and resized with antialiased bilinear interpolation
when its size differs. This module holds the layout the server reports in its conditioning record (checked against the
training tiler when the server starts), the calibration-clip reader and the per-camera crop of a predicted canvas.
Torch is imported lazily.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROLES = ("tp0", "tp1", "wrist")
CANVAS_WH = (1536, 384)
SLOTS = ((0, 0, 512, 384), (512, 0, 512, 384), (1024, 0, 512, 384))  # (x0, y0, w, h) of tp0, tp1, wrist
TIER = "mv_strip3_512_4x3"
# The training data layout's camera directories (a clip already in that layout is read as is).
ROLE_DIRS = {"tp0": "agentview_rgb", "tp1": "agentview_rgb_1", "wrist": "wrist_rgb"}


def read_video(path: str | Path) -> np.ndarray:
    """Decode a whole clip to (T, H, W, C) uint8 with imageio's PyAV plugin (imageio's default plugin as fallback)."""
    import imageio.v3 as iio

    try:
        return iio.imread(str(path), plugin="pyav")
    except Exception:  # noqa: BLE001 - same fallback as the training reader
        return iio.imread(str(path))


def strip_tiler():
    """The training tiler of the shipped strip recipe (``multiview_eval.build_multiview_eval()``); raises when its
    layout differs from the one this module reports."""
    from cosmos_framework.data.vfm.action.multiview_eval import build_multiview_eval

    mv = build_multiview_eval()
    layout = (mv.tier, tuple(mv.canvas_wh), tuple(mv.rects), tuple(mv.expected_roles))
    if layout != (TIER, CANVAS_WH, SLOTS, ROLES):
        raise RuntimeError(f"training tiler layout {layout} differs from the server's "
                           f"{(TIER, CANVAS_WH, SLOTS, ROLES)}")
    return mv


def tile(mv, frames: dict[str, np.ndarray], indices=None):
    """Cameras (role -> (T, H, W, 3) uint8) at ``indices`` (default: every frame) -> (C, L, H, W) uint8 canvas, built
    by the training tiler ``mv`` (``multiview_eval.tile_frames``). ``tp0`` is required, a missing ``tp1`` or ``wrist``
    stays black, and a camera whose length differs from tp0's raises ValueError. ``mv`` keeps per-call state, so tile
    one canvas at a time."""
    from cosmos_framework.data.vfm.action.multiview_eval import tile_frames

    return tile_frames(mv, frames, indices)[0]


def crop_slot(canvas: np.ndarray, role: str) -> np.ndarray:
    """(..., H, W, 3) canvas frames -> the frames of ``role``'s cell."""
    x0, y0, w, h = SLOTS[ROLES.index(role)]
    return np.ascontiguousarray(canvas[..., y0 : y0 + h, x0 : x0 + w, :])


def clip_videos(clip: Path, role_of: dict[str, str]) -> dict[str, np.ndarray]:
    """A calibration clip's camera videos by role: ``<clip>/<camera>/video.mp4`` (harness layout, ``role_of`` maps
    camera -> role) or ``<clip>/<role dir>/video.mp4`` (training data layout). Raises ValueError when one is
    missing."""
    clip = Path(clip)
    if all((clip / ROLE_DIRS[role] / "video.mp4").is_file() for role in ROLES):
        paths = {role: clip / ROLE_DIRS[role] / "video.mp4" for role in ROLES}
    else:
        paths = {}
        for camera, role in role_of.items():
            path = clip / camera / "video.mp4"
            if not path.is_file():
                raise ValueError(f"calibration clip {clip} has no {camera}/video.mp4")
            paths[role] = path
    return {role: read_video(path) for role, path in paths.items()}
