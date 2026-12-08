# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Multi-camera tiling for the gripperhead FDM dataset (``multiview_layout``).

A leaf can hold several third-person cameras (e.g. ``agentview_rgb``, ``agentview_rgb_1``) plus a wrist
camera (``wrist_rgb``). The dataset tiles them into ONE frame per timestep, so the model still
sees a single video. This module holds the geometry and the per-sample slot/dropout draw; the dataset does
the pixel work.

Torch-free and stdlib-only ON PURPOSE: ``cosmos_framework/data/vfm/utils.py`` builds its multi-view
resolution tiers from :func:`multiview_tiers`, so the canvas the dataset renders and the target size the
transform looks up come from the same formula and cannot drift apart.

A layout is a list of SLOT rects in UNIT cells. A unit cell is ``cell_w x cell_h`` px with a square or 4:3
aspect; every view is cropped to its slot's aspect: a too-wide source (16:9) loses both sides equally, a
too-tall one loses rows -- centered for third-person views, anchored by the dataset's ``multiview_wrist_crop_y``
for the wrist (default: keep the bottom, where the gripper is). The LAST slot is the canonical wrist slot::

    strip (n slots)       grid (2x2, 4 slots)     hero (3 slots)      hero_wrist (3 slots)
    +----+----+----+      +----+----+             +---------+         +---------+
    | s0 | s1 | s2 |      | s0 | s1 |             |         |         |         |
    +----+----+----+      +----+----+             |   s0    |         |   s2    |
                          | s2 | s3 |             |         |         | (wrist) |
                          +----+----+             +----+----+         +----+----+
                                                  | s1 | s2 |         | s0 | s1 |
                                                  +----+----+         +----+----+

Both heroes put a 2x2 big view on top of two unit cells, like the DROID ``concat_view`` (wrist on top, the
two shoulder cameras half-size below). ``hero`` gives the big view to a third-person camera and pins the
wrist to the bottom-right cell; ``hero_wrist`` IS the DROID arrangement, the wrist big and the third-person
cameras below.

Views are identified by ROLE, not by file: ``tp0`` is the leaf's main third-person camera, ``tp1..`` its
``<main>_1..`` siblings, ``wrist`` the wrist camera. One slot assignment is drawn per SAMPLE and applied by
role to the calibration, history and current+future items alike, so a camera never changes position
inside a sample.
"""
from __future__ import annotations

import random
from typing import Optional

MULTIVIEW_LAYOUTS = ("strip", "grid", "hero", "hero_wrist")
HERO_LAYOUTS = ("hero", "hero_wrist")
MULTIVIEW_SHUFFLES = ("fixed", "third_person", "all")
# (w, h). Accepts a few spellings because ':' is awkward in some config syntaxes.
_CELL_ASPECTS = {"1:1": (1, 1), "1x1": (1, 1), "square": (1, 1), "4:3": (4, 3), "4x3": (4, 3)}
WRIST_ROLE = "wrist"
# Canvas short side of a hero layout when no cell size is given. A hero is 2 cells wide and 3 (square) or
# 2.25 (4:3) cells tall, so the short side is 2 cell widths: 256-px cells, 512x768 or 512x576 (WxH).
HERO_SHORT_SIDE = 512


def tp_role(k: int) -> str:
    return f"tp{int(k)}"


def parse_layout(layout: object) -> str:
    """Normalize a layout name; ``"none"`` (or empty/false) = multi-view tiling OFF."""
    name = str(layout if layout is not None else "none").strip().lower().replace("-", "_")
    if name in ("", "none", "null", "false", "0", "off"):
        return "none"
    if name not in MULTIVIEW_LAYOUTS:
        raise ValueError(f"multiview_layout must be one of none/{'/'.join(MULTIVIEW_LAYOUTS)}, got {layout!r}")
    return name


def parse_cell_aspect(aspect: object) -> tuple[int, int]:
    key = str(aspect).strip().lower()
    if key not in _CELL_ASPECTS:
        raise ValueError(f"multiview_cell_aspect must be 1:1 (1x1/square) or 4:3 (4x3), got {aspect!r}")
    return _CELL_ASPECTS[key]


def parse_shuffle(shuffle: object) -> str:
    name = str(shuffle).strip().lower().replace("-", "_")
    if name not in MULTIVIEW_SHUFFLES:
        raise ValueError(f"multiview_shuffle must be one of {'/'.join(MULTIVIEW_SHUFFLES)}, got {shuffle!r}")
    return name


def parse_crop_range(value: object, name: str = "crop range") -> tuple[float, float]:
    """``[lo, hi]`` (a pair, or a ``"lo,hi"`` / ``"lo:hi"`` string) -> floats clamped to [0, 1]; lo > hi raises."""
    parts = str(value).replace(":", ",").split(",") if isinstance(value, str) else list(value)
    if len(parts) != 2:
        raise ValueError(f"{name} must be [lo, hi], got {value!r}")
    lo, hi = (min(1.0, max(0.0, float(p))) for p in parts)
    if lo > hi:
        raise ValueError(f"{name} must have lo <= hi, got {value!r}")
    return lo, hi


def num_slots(layout: str, max_third_person: int) -> int:
    """Slot count: a strip is one cell per view (``max_third_person`` + wrist); grid/hero layouts are fixed."""
    if layout == "strip":
        return max(1, int(max_third_person)) + 1
    if layout == "grid":
        return 4
    if layout in HERO_LAYOUTS:
        return 3
    raise ValueError(f"unknown layout {layout!r}")


def layout_slots(layout: str, n_slots: int) -> list[tuple[int, int, int, int]]:
    """Slot rects ``(x, y, w, h)`` in UNIT cells, in slot order (last = wrist slot)."""
    if layout == "strip":
        return [(i, 0, 1, 1) for i in range(n_slots)]
    if layout == "grid":
        return [(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)]
    if layout == "hero":
        return [(0, 0, 2, 2), (0, 2, 1, 1), (1, 2, 1, 1)]
    if layout == "hero_wrist":
        return [(0, 2, 1, 1), (1, 2, 1, 1), (0, 0, 2, 2)]
    raise ValueError(f"unknown layout {layout!r}")


def default_cell_width(layout: str, resolution: object) -> int:
    """Unit-cell width for ``multiview_cell_size=0``: a :data:`HERO_SHORT_SIDE` canvas short side for the hero
    layouts, the base ``resolution`` for strip/grid."""
    if layout in HERO_LAYOUTS:
        return HERO_SHORT_SIDE // 2
    return int(resolution)


def cell_hw(cell_w: int, cell_aspect: tuple[int, int]) -> tuple[int, int]:
    """Unit-cell pixel size ``(cell_h, cell_w)``; ``cell_w`` is the configured width."""
    aw, ah = cell_aspect
    cell_w = int(cell_w)
    if (cell_w * ah) % aw:
        raise ValueError(f"cell width {cell_w} gives a fractional height at aspect {aw}:{ah}")
    return cell_w * ah // aw, cell_w


def canvas_size(layout: str, cell_w: int, cell_aspect: tuple[int, int], n_slots: int) -> tuple[int, int]:
    """Canvas ``(W, H)`` in pixels (the tier convention is (W, H))."""
    ch, cw = cell_hw(cell_w, cell_aspect)
    rects = layout_slots(layout, n_slots)
    uw = max(x + w for x, _, w, _ in rects)
    uh = max(y + h for _, y, _, h in rects)
    return uw * cw, uh * ch


def slot_pixel_rects(layout: str, cell_w: int, cell_aspect: tuple[int, int],
                     n_slots: int) -> list[tuple[int, int, int, int]]:
    """Slot rects ``(x0, y0, w, h)`` in pixels."""
    ch, cw = cell_hw(cell_w, cell_aspect)
    return [(x * cw, y * ch, w * cw, h * ch) for x, y, w, h in layout_slots(layout, n_slots)]


def tier_key(layout: str, cell_w: int, cell_aspect: tuple[int, int], n_slots: int) -> str:
    """Resolution-tier key, e.g. ``mv_strip3_256`` / ``mv_grid_256`` / ``mv_hero_wrist_256_4x3``."""
    name = f"strip{n_slots}" if layout == "strip" else layout
    suffix = "" if tuple(cell_aspect) == (1, 1) else f"_{cell_aspect[0]}x{cell_aspect[1]}"
    return f"mv_{name}_{int(cell_w)}{suffix}"


def _aspect_key(w: int, h: int) -> str:
    from math import gcd
    g = gcd(w, h)
    return f"{w // g},{h // g}"


# Shapes get_vision_data_resolution maps to "768", a bucket the nano shift / encode-chunk tables lack.
_RESOLUTION_768_SHAPES = {(1024, 1024), (1184, 880), (880, 1184), (1360, 768), (768, 1360)}


def multiview_tiers() -> dict[str, dict[str, tuple[int, int]]]:
    """Single-bucket resolution tiers for every supported (layout, cell width, cell aspect).

    Square cells: widths 128..512 in steps of 32. 4:3 cells: widths 128/256/384/512 (heights 96/192/288/384),
    the only ones whose height is a multiple of 32. Every canvas side is then a multiple of 32 (one latent
    token = 16 px VAE x 2 patchify), so slot seams fall on token boundaries. Canvases whose short side is
    over 960 px, or that land on the unsupported "768" shift bucket, are left out.
    """
    tiers: dict[str, dict[str, tuple[int, int]]] = {}
    cells = [((1, 1), w) for w in range(128, 513, 32)] + [((4, 3), w) for w in (128, 256, 384, 512)]
    layouts = [("strip", n) for n in (2, 3, 4)] + [("grid", 4), ("hero", 3), ("hero_wrist", 3)]
    for aspect, cw in cells:
        for layout, n in layouts:
            W, H = canvas_size(layout, cw, aspect, n)
            if min(W, H) > 960 or (H, W) in _RESOLUTION_768_SHAPES:
                continue
            tiers[tier_key(layout, cw, aspect, n)] = {_aspect_key(W, H): (W, H)}
    return tiers


def plan_slots(
    n_slots: int,
    third_person_roles: list[str],
    has_wrist: bool,
    *,
    slot_areas: list[int],
    shuffle: str = "fixed",
    rng: Optional[random.Random] = None,
    p_drop1: float = 0.0,
    p_drop2: float = 0.0,
    max_third_person: Optional[int] = None,
) -> tuple[list[Optional[str]], frozenset[str]]:
    """Draw one sample's slot assignment + view dropout.

    Returns ``(slots, dropped)``: ``slots[i]`` is the role shown in slot ``i`` (``None`` = empty / black) and
    ``dropped`` the roles blacked out for the whole sample.

    At most ``max_third_person`` third-person cameras are shown (and never more than the free slots); when more
    exist, ``rng=None`` (deterministic, eval) keeps the leading ones in canonical order and an rng picks a random
    subset. ``rng=None`` also means canonical placement and no dropout. With an rng:

    * ``fixed``        -- canonical order; only the subset and the dropout are random.
    * ``third_person`` -- the wrist stays in its slot; the third-person cameras take random non-wrist slots.
    * ``all``          -- every role, wrist included, takes a random slot.

    Views fill the LARGEST free slots first (random order among equal areas), so on ``hero`` an empty slot is
    never the big cell while a camera sits in a small one. On ``hero_wrist`` the big cell IS the wrist slot, so it
    stays black when the wrist is missing or dropped (except under ``all``).

    Dropout: with ``p_drop1`` exactly one shown view is blacked out, with ``p_drop2`` exactly two, never all of
    them. Consumes NO randomness when ``shuffle == "fixed"``, both probabilities are 0 and the cameras fit.
    """
    tp = list(third_person_roles)
    wrist = WRIST_ROLE if has_wrist else None
    randomize = rng is not None
    cap = n_slots - 1 if shuffle != "all" else n_slots - (1 if wrist else 0)
    if max_third_person is not None:
        cap = min(cap, max(0, int(max_third_person)))
    if len(tp) > cap:
        # Keep canonical order among the chosen ones; any shuffling happens below.
        chosen = set(rng.sample(tp, cap)) if randomize else set(tp[:cap])
        tp = [r for r in tp if r in chosen]

    def fill(roles: list[str], slot_ids: list[int], random_order: bool) -> dict[int, str]:
        # Largest slot first; ties broken randomly when shuffling, by slot index otherwise.
        keys = {s: (-slot_areas[s], rng.random() if random_order else s) for s in slot_ids}
        order = sorted(slot_ids, key=lambda s: keys[s])
        return dict(zip(order, roles))

    slots: list[Optional[str]] = [None] * n_slots
    if randomize and shuffle == "all":
        roles = tp + ([wrist] if wrist else [])
        rng.shuffle(roles)
        placed = fill(roles, list(range(n_slots)), True)
    else:
        if randomize and shuffle == "third_person":
            rng.shuffle(tp)
        placed = fill(tp, list(range(n_slots - 1)), randomize and shuffle == "third_person")
        if wrist:
            placed[n_slots - 1] = wrist
    for s, role in placed.items():
        slots[s] = role

    dropped: frozenset[str] = frozenset()
    shown = [r for r in slots if r is not None]
    if randomize and (p_drop1 > 0.0 or p_drop2 > 0.0) and len(shown) > 1:
        u = rng.random()
        k = 1 if u < p_drop1 else (2 if u < p_drop1 + p_drop2 else 0)
        k = min(k, len(shown) - 1)
        if k > 0:
            dropped = frozenset(rng.sample(shown, k))
    return slots, dropped
