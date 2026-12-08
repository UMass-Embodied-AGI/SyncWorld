#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Record one world-model calibration clip per RoboLab task (``policy_harness/robolab_bridge/calibration.py``).

Run with the Python of an Isaac Lab + RoboLab installation on an RTX GPU, before the harness episodes that use the
clips, for example:

    python scripts/record_calibration.py --headless --task BananaInBowlTask MarkerInMugTask \
        --output-root <calibration_root>

Each task gets ``<output-root>/<task>/`` (``<camera>/video.mp4``, ``pose.pkl``, ``move_range.pkl``,
``calibration.json`` and, written last, ``commanded_matrix.npy``; the sweep's signs and magnitudes are drawn from a
seed of the task name) recorded in the task's default scene with RoboLab's absolute end-effector IK action space, the
given cameras and the gripper rendering fix, so the clip shows what the episodes show. A task whose clip is complete is skipped. Pass
the root to ``scripts/run_robolab.py --world-model-calibration``.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

COMPONENT_ROOT = Path(__file__).resolve().parent.parent  # holds the policy_harness package
sys.path.insert(0, str(COMPONENT_ROOT))

import cv2  # noqa: E402,F401  -- RoboLab requires cv2 before isaaclab
from isaaclab.app import AppLauncher  # noqa: E402
from policy_harness.robolab_bridge.app import close_app  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", nargs="+", required=True, help="RoboLab task names.")
parser.add_argument("--output-root", type=Path, required=True, help="One calibration clip directory per task.")
parser.add_argument(
    "--cameras",
    nargs="+",
    default=["over_shoulder_left_camera", "over_shoulder_right_camera", "wrist_cam"],
    help="Cameras to record: those the world-model server reads.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from policy_harness.robolab_bridge import calibration, gripper_render  # noqa: E402
from policy_harness.robolab_bridge.runner import register_tasks  # noqa: E402


def main() -> None:
    from robolab.constants import set_output_dir
    from robolab.core.environments.factory import get_envs
    from robolab.core.environments.runtime import create_env

    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    register_tasks(args.task, tuple(args.cameras))
    gripper_render.install(root / "robot_assets")
    for task_env in get_envs(task=args.task):
        directory = root / task_env
        if (directory / "commanded_matrix.npy").exists():  # written last: the clip is complete
            print(f"[record_calibration] {task_env}: clip exists; skipping", flush=True)
            continue
        if directory.exists():
            print(f"[record_calibration] {task_env}: incomplete clip (no commanded_matrix.npy); recording it again",
                  flush=True)
        set_output_dir(str(root / "_robolab" / task_env))
        env, _ = create_env(task_env, device=args.device, num_envs=1, policy="calibration")
        try:
            env.reset()
            obs, _ = env.reset()
            metadata = calibration.record(env, obs, list(args.cameras), directory, seed=calibration.task_seed(task_env))
        finally:
            env.close()
        print(f"[record_calibration] {task_env}: {json.dumps(metadata)}", flush=True)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception as error:  # report and close the app so the process exits
        print(f"[record_calibration] terminated with error: {error}")
        traceback.print_exc()
        code = 1
    close_app(simulation_app, code)
    sys.exit(code)
