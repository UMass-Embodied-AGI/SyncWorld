# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The agent configuration a harness run uses (``runner.py``), kept free of RoboLab and Isaac Sim imports so that tests
build it from an argv exactly as a run does.

``astra_config`` maps the options to ``AstraConfig``: the preview note (world model: the alignment note with
``--astra-wm-alignment``, else the server's preview note; oracle: ``ASTRA_ORACLE_NOTE``) and one world-model round per
16 rows.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

from policy_harness.astra import AstraConfig, world_model_note_align
from policy_harness.world_model import preview_note

# What the policy is told the oracle's previews are (the world model's: world_model.preview_note).
ASTRA_ORACLE_NOTE = (
    "Previews are rendered by the simulator from the current state and show what executing the chunk will produce."
)
WORLD_MODEL_ROUND = 16  # rows of one SyncWorld round: world-model previews are padded to whole rounds


def astra_preview_size(max_side: int) -> str:
    """The shown size of a 512x384 world-model tile with --astra-preview-max-side (0: the observation size, 384)."""
    width = min(512, max_side or 384)
    return f"{width}x{width * 3 // 4}"


def astra_config(
    args: argparse.Namespace,
    *,
    imagination_enabled: bool,
    world_model: bool,
    world_model_info: dict[str, Any],
    preview_cameras: Sequence[str],
) -> AstraConfig:
    """The agent configuration of ``args``: ``world_model`` whether the previews come from world-model servers (whose
    registry entry is ``world_model_info``, predicting ``preview_cameras`` among the policy's cameras)."""
    return AstraConfig(
        imagination_enabled=imagination_enabled,
        max_imaginations_per_decision=args.max_imaginations_per_decision,
        max_imaginations_per_phase=args.max_imaginations_per_phase or None,
        # whole 16-row SyncWorld rounds per preview (the oracle rolls out the rows exactly)
        imagine_block=WORLD_MODEL_ROUND if world_model else None,
        preview_note=((world_model_note_align(astra_preview_size(args.astra_preview_max_side), args.astra_preview_zoom)
                       if args.astra_wm_alignment else preview_note(world_model_info, preview_cameras))
                      if world_model
                      else ASTRA_ORACLE_NOTE if imagination_enabled else ""),
        preview_budget_in_prompt=args.astra_preview_budget_note,
        preview_rows=args.astra_preview_rows or None,
        preview_until_change=args.astra_wm_alignment,
        preview_max_side=args.astra_preview_max_side or None,
        reposition_after_rejection=args.astra_reposition_after_rejection,
        gripper_state_in_prompt=args.astra_gripper_state,
    )
