# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Run harness episodes in RoboLab; import only after Isaac Sim's ``AppLauncher`` has started the app.

Environments use RoboLab's absolute end-effector IK action space and the model writes every action row. The same oracle
previews candidates for the agent and replays them for the client, so an executed imagined candidate follows its
imagination.

``run_harness`` is the body of ``run_robolab.py`` and of every request served by ``serve_robolab.py``, so
both produce the same outputs. Each call creates its tasks' environments and closes them again: RoboLab
fixes an environment's recording directory when it is created, so an environment cannot be reused for a
request with a different output directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import robolab.constants
from robolab.constants import DEFAULT_TASK_SUBFOLDERS, set_output_dir
from robolab.registrations.droid.auto_env_registrations_abs_ik import auto_register_droid_abs_ik_envs

from policy_harness.astra import AstraAgent, StepHistory
from policy_harness.llm import ClaudeConfig, ClaudePolicyModel, CodexConfig, CodexPolicyModel, PolicyModel
from policy_harness.robolab_bridge import gripper_render
from policy_harness.robolab_bridge.astra_setup import astra_config
from policy_harness.robolab_bridge.client import HarnessClient
from policy_harness.robolab_bridge.options import check_harness_args
from policy_harness.robolab_bridge.oracle import RoboLabOracle
from policy_harness.robolab_bridge.runs import run_task
from policy_harness.robolab_bridge.views import GRIPPER_CAMERAS, PreviewZoom, camera_from_cfg
from policy_harness.world_model import EpisodeFrames, WorldModelImaginer, WorldModelServers

POLICY_NAME = "codex_harness"  # the policy name RoboLab records for harness episodes (either backend)
# The extra cameras each task's environment name is currently registered with.
_registered: dict[str, tuple[str, ...]] = {}
# RoboLab's default DROID cameras (camera_presets.WRIST_LEFT); others are added to the scene on request.
DEFAULT_SCENE_CAMERAS = ("over_shoulder_left_camera", "wrist_cam")
# Scene cameras in RoboLab's preset order (camera_presets.WRIST_LEFT_RIGHT_HEAD).
SCENE_CAMERA_ORDER = ("over_shoulder_left_camera", "over_shoulder_right_camera", "head_camera", "wrist_cam")


def camera_configs(cameras: tuple[str, ...]) -> list[type]:
    """RoboLab camera configuration classes of the default cameras plus ``cameras``, in preset order."""
    from robolab.robots.droid import WristCameraCfg
    from robolab.variations.camera import HeadCameraCfg, OverShoulderLeftCameraCfg, OverShoulderRightCameraCfg

    classes = {
        "over_shoulder_left_camera": OverShoulderLeftCameraCfg,
        "over_shoulder_right_camera": OverShoulderRightCameraCfg,
        "head_camera": HeadCameraCfg,
        "wrist_cam": WristCameraCfg,
    }
    unknown = set(cameras) - set(classes)
    if unknown:
        raise ValueError(f"unknown RoboLab cameras {sorted(unknown)}; known: {sorted(classes)}")
    wanted = set(DEFAULT_SCENE_CAMERAS) | set(cameras)
    return [classes[name] for name in SCENE_CAMERA_ORDER if name in wanted]


def register_tasks(tasks: list[str], cameras: tuple[str, ...] = ()) -> None:
    """Register each task with RoboLab's absolute end-effector IK action space unless it already is; RoboLab
    regenerates the configuration class on every call.

    The scene gets the ``cameras`` beyond RoboLab's default left shoulder and wrist cameras (a multi-view world model
    reads the right shoulder camera too); a task last registered with other cameras is registered again, which replaces
    the earlier registration.
    """
    extra = tuple(sorted(set(cameras) - set(DEFAULT_SCENE_CAMERAS)))
    missing = [task for task in tasks if _registered.get(task) != extra]
    if missing:
        auto_register_droid_abs_ik_envs(
            task_dirs=list(DEFAULT_TASK_SUBFOLDERS),
            task=missing,
            cameras=camera_configs(extra) if extra else None,
        )
        _registered.update((task, extra) for task in missing)


def _json_ready(values: dict[str, Any]) -> dict[str, Any]:
    return {key: str(value) if isinstance(value, Path) else value for key, value in values.items()}


def run_harness(
    args: argparse.Namespace, *, device: str, headless: bool, provenance: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Run ``args.num_runs`` episodes of every task in ``args.task``; returns the episode results written."""
    from robolab.core.environments.factory import get_envs
    from robolab.core.environments.runtime import create_env
    from robolab.core.logging.results import get_run_data, init_experiment, summarize_experiment_results
    from robolab.eval.episode import run_episode
    from robolab.eval.summarize import summarize_run

    check_harness_args(args)
    robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = True
    world_model = WorldModelServers(args.world_model_registry) if args.imagination == "world_model" else None
    world_model_info = world_model.server() if world_model is not None else {}
    world_model_cameras = list(world_model_info.get("cameras", []))
    register_tasks(args.task, cameras=tuple(dict.fromkeys([*args.cameras, *world_model_cameras])))

    preview_zoom_cameras = [camera for camera in args.cameras if camera not in GRIPPER_CAMERAS]
    output_dir = args.output_dir.resolve()
    # A worker serves requests with and without the fix; the patched USD sits next to the epNN directories, so a task's
    # episodes share one copy.
    if args.gripper_fix == "uninstance":
        gripper_render.install(output_dir.parent / "robot_assets")
    else:
        gripper_render.uninstall()
    output_dir.mkdir(parents=True, exist_ok=True)
    recorded = _json_ready(vars(args))
    recorded.update(device=device, headless=headless)
    if provenance:
        recorded["provenance"] = provenance
    (output_dir / "harness_args.json").write_text(json.dumps(recorded, indent=2))
    episode_results_file, episode_results = init_experiment(str(output_dir))
    previous = len(episode_results)

    policy_model: PolicyModel
    if args.backend == "claude":
        if args.service_tier:
            raise ValueError("--service-tier applies only to --backend codex")
        policy_model = ClaudePolicyModel(
            ClaudeConfig(
                workdir=output_dir / "claude_workdir",
                model=args.model,
                effort=args.reasoning_effort,
                gate_dir=args.claude_gate_dir,
                max_concurrent=args.claude_max_concurrent,
                min_interval_s=args.claude_min_interval,
                **({"claude_bin": args.claude_bin} if args.claude_bin else {}),
            )
        )
    else:
        policy_model = CodexPolicyModel(
            CodexConfig(
                workdir=output_dir / "codex_workdir",
                codex_home=output_dir / "codex_home",
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                service_tier=args.service_tier,
                lean_context=not args.full_codex_context,
            )
        )
    imagination_enabled = args.imagination != "none"
    preview_cameras = [camera for camera in world_model_cameras if camera in args.cameras]
    if world_model is not None and not preview_cameras:
        raise ValueError(f"the world model predicts {world_model_cameras}, none of which is among --cameras")
    agent_config = astra_config(
        args, imagination_enabled=imagination_enabled, world_model=world_model is not None,
        world_model_info=world_model_info, preview_cameras=preview_cameras,
    )

    for task_env in get_envs(task=args.task):
        scene_output_dir = output_dir / task_env
        scene_output_dir.mkdir(parents=True, exist_ok=True)
        set_output_dir(str(scene_output_dir))
        env, env_cfg = create_env(task_env, device=device, num_envs=1, policy=POLICY_NAME)
        try:
            oracle = (
                RoboLabOracle(env, args.cameras, follow_imagination=not args.no_follow_imagination)
                if imagination_enabled and world_model is None
                else None
            )
            frames = None
            imaginer: RoboLabOracle | WorldModelImaginer | None = oracle
            if world_model is not None:
                calibration = None
                if args.world_model_calibration is not None:
                    calibration = args.world_model_calibration.resolve() / task_env
                    if not (calibration / "pose.pkl").is_file():
                        raise FileNotFoundError(f"no calibration clip for {task_env} in {calibration}")
                frames = EpisodeFrames(world_model_cameras)
                previews = scene_output_dir / "world_model_previews"
                imaginer = WorldModelImaginer(world_model, frames, preview_cameras, calibration, save_dir=previews)
                (scene_output_dir / "world_model_server.json").write_text(
                    json.dumps({**imaginer.server_info, "calibration_dir": calibration and str(calibration)}, indent=2)
                )
            preview_zoom = None
            if args.astra_preview_zoom:
                preview_zoom = PreviewZoom(
                    {camera: camera_from_cfg(camera, getattr(env_cfg.scene, camera), on_gripper=False)
                     for camera in preview_zoom_cameras if camera in preview_cameras},
                    size_px=args.astra_preview_zoom,
                )
            agent = AstraAgent(
                model=policy_model,
                imaginer=imaginer,
                config=agent_config,
                cameras=args.cameras,
                trace_root=scene_output_dir / "harness",
                preview_zoom=preview_zoom,
            )
            client = HarnessClient(
                agent,
                cameras=args.cameras,
                episode_prefix=task_env,
                history=StepHistory(args.cameras),
                oracle=oracle,
                frames=frames,
            )

            def harness_fields(agent: Any = agent, imaginer: Any = imaginer) -> dict[str, Any]:
                return {
                    "harness_imagination": args.imagination,
                    "harness_backend": args.backend,
                    "harness_model": args.model,
                    "harness_stats": dict(agent.stats),
                    "harness_world_model": None if world_model is None else imaginer.source,
                    "harness_gripper_fix": args.gripper_fix,
                }

            def finished_run(
                *, run_idx: int, extra_fields: dict[str, Any], env: Any = env, env_cfg: Any = env_cfg,
                task_env: str = task_env, scene_output_dir: Path = scene_output_dir, **outputs: Any,
            ) -> Any:
                return summarize_run(
                    env=env,
                    env_cfg=env_cfg,
                    num_envs=1,
                    run_idx=run_idx,
                    run_name=f"{task_env}_{run_idx}",
                    task_env=task_env,
                    scene_output_dir=str(scene_output_dir),
                    policy=POLICY_NAME,
                    episode_results_file=episode_results_file,
                    enable_subtask_progress=True,
                    extra_fields=extra_fields,
                    **outputs,
                )

            def play(run_idx: int, env: Any = env, env_cfg: Any = env_cfg, client: HarnessClient = client) -> Any:
                return run_episode(
                    env=env,
                    env_cfg=env_cfg,
                    episode=run_idx,
                    client=client,
                    headless=headless,
                    save_videos=True,
                    video_mode="all",
                )

            episode_results = run_task(
                task_env=task_env,
                num_runs=args.num_runs,
                env=env,
                client=client,
                imaginer=imaginer,
                scene_output_dir=scene_output_dir,
                episode_results=episode_results,
                get_run_data=get_run_data,
                play=play,
                summarize=finished_run,
                extra_fields=harness_fields,
                stop_after_success=getattr(args, "stop_after_success", False),
                neutral_trace_names=getattr(args, "neutral_trace_names", False),
            )
        finally:
            env.close()

    summarize_experiment_results(episode_results, show_timing=True)
    return list(episode_results[previous:])
