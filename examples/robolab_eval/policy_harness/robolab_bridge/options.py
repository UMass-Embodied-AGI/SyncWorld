# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Command-line options of a harness evaluation, shared by ``run_robolab.py`` and the episode server.

Only the standard library is imported, so the queue client can validate requests without Isaac Sim.
Isaac Sim's own launcher options (``--headless``, ``--device``, ...) are not part of this parser: a
standalone run adds them itself, and the episode server fixes them once per worker process.

The policy follows the Astra report's Direct Policy defaults (``policy_harness.astra``): 3-15 absolute end-effector rows
per call, the left shoulder, right shoulder and wrist views at 384x216 with observations at t-14, t-7 and t, gripper and
camera geometry in the prompt, and a new model thread every decision. The ``--astra-*`` options adjust its previews and
prompt.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ASTRA_CAMERAS = ("over_shoulder_left_camera", "over_shoulder_right_camera", "wrist_cam")  # astra.CAMERAS


def harness_parser(description: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", nargs="+", required=True, help="RoboLab task names.")
    parser.add_argument("--num-runs", type=int, default=1, help="Sequential episodes per task.")
    parser.add_argument(
        "--stop-after-success",
        action="store_true",
        help="End a task's runs after the first successful one (tries at the task's one starting layout).",
    )
    parser.add_argument(
        "--neutral-trace-names",
        action="store_true",
        help="Name each run's trace directory <task>_<8 random hex digits> instead of <task>_run<index>: the policy "
        "sees the paths of its images, which would otherwise say which run of the request it is in.",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Results, videos and harness traces.")
    parser.add_argument(
        "--imagination",
        choices=["oracle", "world_model", "none"],
        default="none",
        help="'world_model' asks a video world-model server (--world-model-registry), which names the cameras it "
        "reads; previews show those among --cameras; 'none' (default) removes the tool; 'oracle' previews plans in "
        "the simulator itself.",
    )
    parser.add_argument(
        "--world-model-registry",
        type=Path,
        default=None,
        help="Directory where world-model servers publish their address (serve_world_model.py --registry).",
    )
    parser.add_argument(
        "--world-model-calibration",
        type=Path,
        default=None,
        help="Root of calibration clips from record_calibration.py, one <task> directory each; every preview "
        "conditions on its task's clip. Without it a multi-view server uses its null calibration.",
    )
    parser.add_argument(
        "--gripper-fix",
        choices=["none", "uninstance"],
        default="none",
        help="'uninstance' spawns the robot from a copy of its USD whose gripper parts are not instanceable, so "
        "camera images show the Robotiq base and fingers; required with --imagination world_model.",
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=list(ASTRA_CAMERAS),
        help="Cameras shown to the policy. Must be the left shoulder, right shoulder and wrist cameras in this order "
        "(the default); other sets are refused.",
    )
    parser.add_argument(
        "--backend",
        choices=["codex", "claude"],
        default="codex",
        help="'codex' runs GPT through the Codex CLI, 'claude' runs Claude through Claude Code (claude -p).",
    )
    parser.add_argument("--model", default="gpt-6.1-sol", help="Model; with --backend claude, e.g. claude-sonnet-5-5.")
    parser.add_argument("--reasoning-effort", default="medium", help="Codex reasoning effort or Claude --effort.")
    parser.add_argument(
        "--service-tier", choices=["fast"], default=None, help="Codex fast mode (priority tier); standard by default."
    )
    parser.add_argument("--claude-bin", default=None, help="Claude Code executable; defaults to the installed one.")
    parser.add_argument(
        "--claude-gate-dir",
        type=Path,
        default=None,
        help="Directory shared by every worker that paces Claude calls and records subscription usage.",
    )
    parser.add_argument(
        "--claude-max-concurrent", type=int, default=0, help="Claude calls at once across the gate; 0 is unlimited."
    )
    parser.add_argument(
        "--claude-min-interval", type=float, default=0.0, help="Seconds between the starts of two Claude calls."
    )
    parser.add_argument(
        "--full-codex-context",
        action="store_true",
        help="Keep Codex's default coding-agent context (skills, tools, environment); stripped by default.",
    )
    parser.add_argument(
        "--max-imaginations-per-decision",
        type=int,
        default=3,
        help="Previews per decision, including the original plan.",
    )
    parser.add_argument(
        "--max-imaginations-per-phase",
        type=int,
        default=0,
        help="Previews per gripper phase: every executed plan that closes or opens the gripper starts a new phase "
        "with this many; 0 (default) leaves phases unlimited (the decision budget still applies).",
    )
    parser.add_argument(
        "--no-follow-imagination",
        action="store_true",
        help="Re-simulate imagined plans freely instead of making their real execution follow the imagination.",
    )
    parser.add_argument(
        "--astra-preview-budget-note",
        action="store_true",
        help="Preview arms: every observation turn says how many previews remain in the decision and the gripper "
        "phase, or that the phase's previews are used up (decisions are stateless, so the policy cannot track the "
        "phase budget itself).",
    )
    parser.add_argument(
        "--astra-preview-rows",
        type=int,
        default=0,
        help="Preview arms: a preview holds exactly this many rows planned past the decisive moment (e.g. 16), shows "
        "the views after each quarter of it, and executing a previewed chunk runs only its first 3-15 rows (reply "
        "field execute_steps); the next decision starts from the real state. 0 (default): previews cover the proposed "
        "3-15 rows, all executed.",
    )
    parser.add_argument(
        "--astra-wm-alignment",
        action="store_true",
        help="With --imagination world_model and --astra-preview-rows: a chunk that closes or opens the gripper is "
        "rendered and shown only up to the last row before the change, and the policy judges only the alignment there "
        "(never the model's drawn grasp result); the change and what follows execute with the chunk.",
    )
    parser.add_argument(
        "--astra-gripper-state",
        action="store_true",
        help="Every arm: each observation states the gripper command in force and the control step it was given at, "
        "and the developer prompt explains that gripper_pos (measured closure) lags it - e.g. stays near 0 while the "
        "fingers are pressed against an object.",
    )
    parser.add_argument(
        "--astra-preview-zoom",
        type=int,
        default=0,
        help="With --astra-wm-alignment: the last preview frame before a gripper change also shows the fixed cameras "
        "enlarged around the planned fingertips - a square of this many camera pixels (e.g. 240) shown at 384x384. 0 "
        "(default): off.",
    )
    parser.add_argument(
        "--astra-reposition-after-rejection",
        type=int,
        default=0,
        metavar="N",
        help="With --astra-wm-alignment: after a decision rejected every previewed chunk, the new rows executed "
        "instead may not open or close the gripper, unless N such decisions came in a row. 0 (default): off.",
    )
    parser.add_argument(
        "--astra-preview-max-side",
        type=int,
        default=0,
        help="Preview arms: longest side of the shown preview images (world-model tiles are 512x384); 0 (default): "
        "the observation size (384).",
    )
    return parser


def check_harness_args(args: argparse.Namespace) -> None:
    """Reject option combinations the parser cannot express; raises ``ValueError``."""
    check_astra_args(args)
    if args.imagination == "world_model":
        if args.world_model_registry is None:
            raise ValueError("--imagination world_model needs --world-model-registry")
        if args.gripper_fix != "uninstance":
            raise ValueError("--imagination world_model needs --gripper-fix uninstance (frames must show the gripper)")
    elif args.world_model_registry is not None or args.world_model_calibration is not None:
        raise ValueError("--world-model-registry and --world-model-calibration apply only to --imagination world_model")


def check_astra_args(args: argparse.Namespace) -> None:
    """The three views of the Astra report's Direct Policy and a consistent set of --astra-* options."""
    if tuple(args.cameras) != ASTRA_CAMERAS:
        raise ValueError(f"--cameras must be {' '.join(ASTRA_CAMERAS)} (in this order)")
    if getattr(args, "astra_preview_zoom", 0) and (not getattr(args, "astra_wm_alignment", False)
                                                  or not 64 <= args.astra_preview_zoom <= 720):
        raise ValueError("--astra-preview-zoom needs --astra-wm-alignment and must be between 64 and 720")
    if args.imagination != "none":
        check_astra_images(args, "--astra-preview-zoom" if getattr(args, "astra_preview_zoom", 0)
                           else "--max-imaginations-per-decision")
    if getattr(args, "astra_reposition_after_rejection", 0) and not getattr(args, "astra_wm_alignment", False):
        raise ValueError("--astra-reposition-after-rejection needs --astra-wm-alignment")
    if getattr(args, "astra_wm_alignment", False):
        if args.imagination != "world_model" or not getattr(args, "astra_preview_rows", 0):
            raise ValueError("--astra-wm-alignment needs --imagination world_model and --astra-preview-rows")
    side = getattr(args, "astra_preview_max_side", 0)
    if side and (args.imagination == "none" or not 128 <= side <= 1024):
        raise ValueError("--astra-preview-max-side needs previews and must be between 128 and 1024")
    rows = getattr(args, "astra_preview_rows", 0)
    if rows and not 16 <= rows <= 32:
        raise ValueError("--astra-preview-rows must be 0 (off) or between 16 and 32")
    if rows and args.imagination == "none":
        raise ValueError("--astra-preview-rows needs previews (--imagination oracle or world_model)")
    if getattr(args, "astra_preview_budget_note", False) and args.imagination == "none":
        raise ValueError("--astra-preview-budget-note needs previews (--imagination oracle or world_model)")


# Codex refuses requests holding more than this many images. A decision is one thread, so check_astra_images refuses
# settings under which one decision could hold more.
CODEX_MAX_IMAGES = 50


def astra_decision_images(args: argparse.Namespace, previews: int | None = None) -> int:
    """The most images one decision thread holds with ``previews`` previews (default --max-imaginations-per-decision):
    3 observations x the cameras; per preview 4 frames (--astra-preview-rows quarters, alignment cuts) or 2 (the middle
    and the last row) x the cameras, plus the enlarged fixed cameras of --astra-preview-zoom."""
    cameras = len(args.cameras)
    zoom = bool(getattr(args, "astra_preview_zoom", 0))
    if previews is None:
        previews = getattr(args, "max_imaginations_per_decision", 3) if args.imagination != "none" else 0
    frames = 4 if getattr(args, "astra_preview_rows", 0) or zoom else 2
    return 3 * cameras + previews * (frames * cameras + (cameras - 1 if zoom else 0))


def check_astra_images(args: argparse.Namespace, option: str) -> None:
    """Refuse ``option`` when a decision could hold more than CODEX_MAX_IMAGES images."""
    if astra_decision_images(args) > CODEX_MAX_IMAGES:
        fits = [count for count in range(CODEX_MAX_IMAGES) if astra_decision_images(args, count) <= CODEX_MAX_IMAGES]
        most = max(fits, default=0)
        raise ValueError(f"{option} allows at most {most} previews per decision (--max-imaginations-per-decision): "
                         f"Codex refuses requests holding more than {CODEX_MAX_IMAGES} images")
