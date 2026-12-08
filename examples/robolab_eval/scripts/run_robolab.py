#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Evaluate the harness policy (Codex or Claude) on RoboLab tasks.

Run with the Python of an Isaac Lab + RoboLab installation on an RTX GPU, for example a run without previews (the
``none`` template of configs/arms.toml):

    python scripts/run_robolab.py --headless --task GrabABagelTask --imagination none --gripper-fix uninstance \\
        --astra-gripper-state --output-dir <run_dir>

Environments are registered with RoboLab's absolute end-effector IK action space (DROID robot); the policy's absolute
end-effector rows are sent as the IK targets. One environment per task; episodes run sequentially.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

COMPONENT_ROOT = Path(__file__).resolve().parent.parent  # holds the policy_harness package
sys.path.insert(0, str(COMPONENT_ROOT))

import cv2  # noqa: E402,F401  -- RoboLab requires cv2 before isaaclab
from isaaclab.app import AppLauncher  # noqa: E402
from policy_harness.robolab_bridge.app import close_app  # noqa: E402
from policy_harness.robolab_bridge.options import check_harness_args, harness_parser  # noqa: E402

parser = harness_parser(__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
try:
    check_harness_args(args)  # before Isaac Sim starts
except ValueError as error:
    parser.error(str(error))

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from policy_harness.robolab_bridge.runner import run_harness  # noqa: E402


def main() -> None:
    run_harness(args, device=args.device, headless=args.headless)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception as error:  # report and close the app so the process exits
        print(f"[policy_harness] terminated with error: {error}")
        traceback.print_exc()
        code = 1
    close_app(simulation_app, code)
    sys.exit(code)
