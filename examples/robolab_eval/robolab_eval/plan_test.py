# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Plan argv parity with the reference runs, ordering, calibration modes, episodes, resume merge."""

import hashlib

import pytest

from robolab_eval import plan
from robolab_eval.config import ConfigError, ensure_harness_importable, load_all

# The harness argv of the six arms' reference runs with their three paths replaced by placeholders (task as {task}).
# Every row of an arm equals its template, except RubiksCubeAndBananaTask in the world-model arms, whose rows omit the
# "--world-model-calibration {calibration}" pair (null calibration).
REFERENCE_TEMPLATES = {
    "preview-gpt-low": (
        "--task {task} --imagination world_model --world-model-registry {registry} "
        "--world-model-calibration {calibration} --max-imaginations-per-decision 2 "
        "--max-imaginations-per-phase 8 --astra-preview-budget-note --astra-preview-rows 16 "
        "--astra-wm-alignment --astra-reposition-after-rejection 1 --astra-preview-zoom 240 --cameras "
        "over_shoulder_left_camera over_shoulder_right_camera wrist_cam --model "
        "gpt-6.1-sol --reasoning-effort low --gripper-fix uninstance --astra-gripper-state "
        "--neutral-trace-names --output-dir {output_dir} --num-runs 1"
    ),
    "preview-opus-medium": (
        "--task {task} --imagination world_model --world-model-registry {registry} "
        "--world-model-calibration {calibration} --max-imaginations-per-decision 2 "
        "--max-imaginations-per-phase 8 --astra-preview-budget-note --astra-preview-rows 16 "
        "--astra-wm-alignment --astra-reposition-after-rejection 1 --astra-preview-zoom 240 --cameras "
        "over_shoulder_left_camera over_shoulder_right_camera wrist_cam --backend claude "
        "--model claude-opus-5-5 --reasoning-effort medium --gripper-fix uninstance --astra-gripper-state "
        "--neutral-trace-names --output-dir {output_dir} --num-runs 1"
    ),
    "preview-gpt-medium": (
        "--task {task} --imagination world_model --world-model-registry {registry} "
        "--world-model-calibration {calibration} --max-imaginations-per-decision 2 "
        "--max-imaginations-per-phase 8 --astra-preview-budget-note --astra-preview-rows 16 "
        "--astra-wm-alignment --astra-reposition-after-rejection 1 --astra-preview-zoom 240 --cameras "
        "over_shoulder_left_camera over_shoulder_right_camera wrist_cam --model "
        "gpt-6.1-sol --reasoning-effort medium --gripper-fix uninstance --astra-gripper-state "
        "--neutral-trace-names --output-dir {output_dir} --num-runs 1"
    ),
    "nopreview-gpt-low": (
        "--task {task} --imagination none --cameras over_shoulder_left_camera "
        "over_shoulder_right_camera wrist_cam --model gpt-6.1-sol --reasoning-effort low --gripper-fix "
        "uninstance --astra-gripper-state --neutral-trace-names --output-dir {output_dir} --num-runs 1"
    ),
    "nopreview-gpt-medium": (
        "--task {task} --imagination none --cameras over_shoulder_left_camera "
        "over_shoulder_right_camera wrist_cam --model gpt-6.1-sol --reasoning-effort medium --gripper-fix "
        "uninstance --astra-gripper-state --neutral-trace-names --output-dir {output_dir} --num-runs 1"
    ),
    "nopreview-opus-medium": (
        "--task {task} --imagination none --cameras over_shoulder_left_camera "
        "over_shoulder_right_camera wrist_cam --backend claude --model claude-opus-5-5 --reasoning-effort "
        "medium --gripper-fix uninstance --astra-gripper-state --neutral-trace-names --output-dir "
        "{output_dir} --num-runs 1"
    ),
}
CAL_PAIR = "--world-model-calibration {calibration} "


def _expected(arm_key: str, task: str, calibration: str, registry: str, calib_root: str, out: str) -> list[str]:
    template = REFERENCE_TEMPLATES[arm_key]
    if calibration == "null":
        template = template.replace(CAL_PAIR, "")
    filled = template.format(task=task, registry=registry, calibration=calib_root, output_dir=out)
    return filled.split(" ")


@pytest.fixture(scope="module")
def configs():
    return load_all()


@pytest.mark.parametrize("arm_key", sorted(REFERENCE_TEMPLATES))
def test_argv_token_identical_to_reference(arm_key, configs, tmp_path):
    run_dir = tmp_path / "run_x"
    calib = tmp_path / "clips"
    entries = plan.build_plan(configs, [arm_key], run_dir=run_dir, calibration_root=calib, episodes=[1, 7])
    assert len(entries) == 15 * 2
    arm = configs.arm(arm_key)
    for entry in entries:
        mode = "null" if (arm.kind == "none" or entry.task == "RubiksCubeAndBananaTask") else "clip"
        assert entry.calibration == mode
        want = _expected(arm_key, entry.task, mode, str((run_dir / "registry").resolve()), str(calib.resolve()),
                         entry.output_dir)
        assert list(entry.argv) == want, entry.key
        assert entry.output_dir.endswith(f"/episodes/{arm.label}/{entry.task}/ep{entry.episode:02d}")


def test_order_longest_first(configs, tmp_path):
    entries = plan.build_plan(configs, ["nopreview-gpt-low"], run_dir=tmp_path / "r", calibration_root=tmp_path)
    keys = [(-e.steps, e.task, e.episode) for e in entries]
    assert keys == sorted(keys)
    label = configs.arm("nopreview-gpt-low").label
    assert entries[0].key == f"{label}/BananaThenRubiksCubeTask/ep01"
    assert entries[-1].task == "BowlStackingLeftOnRightTask" and entries[-1].episode == 10
    assert {e.max_minutes for e in entries if e.steps == 900} == {135.0}
    assert {e.max_minutes for e in entries if e.steps == 300} == {60.0}
    assert {e.max_attempts for e in entries} == {2}


def test_calibration_override(configs, tmp_path):
    modes = plan.calibration_modes(configs, "clip")
    entries = plan.build_plan(configs, ["preview-gpt-low"], run_dir=tmp_path / "r", calibration_root=tmp_path,
                              tasks=["RubiksCubeAndBananaTask"], episodes=[1], modes=modes)
    assert "--world-model-calibration" in entries[0].argv
    modes = plan.calibration_modes(configs, "null")
    entries = plan.build_plan(configs, ["preview-gpt-low"], run_dir=tmp_path / "r", calibration_root=tmp_path,
                              tasks=["GrabABagelTask"], episodes=[1], modes=modes)
    assert "--world-model-calibration" not in entries[0].argv
    with pytest.raises(ConfigError):
        plan.calibration_modes(configs, "maybe")


def test_parse_episodes(configs):
    ts = configs.taskset
    assert plan.parse_episodes(None, ts) == list(range(1, 11))
    assert plan.parse_episodes("172", ts) == [172]
    assert plan.parse_episodes("smoke", ts) == [172]
    assert plan.parse_episodes("1,3,5", ts) == [1, 3, 5]
    assert plan.parse_episodes("1-3,7", ts) == [1, 2, 3, 7]
    for bad in ("0", "3-1", "x", "1-"):
        with pytest.raises(ConfigError):
            plan.parse_episodes(bad, ts)


def test_merge_plan_resume_and_conflict(configs, tmp_path):
    run_dir = tmp_path / "run_m"
    first = plan.build_plan(configs, ["nopreview-gpt-low"], run_dir=run_dir, calibration_root=tmp_path, episodes=[1])
    plan.merge_plan(run_dir, first, {"taskset": "s15"})
    more = plan.build_plan(configs, ["nopreview-gpt-low"], run_dir=run_dir, calibration_root=tmp_path, episodes=[1, 2])
    merged = plan.merge_plan(run_dir, more, {"taskset": "s15"})
    assert len(merged) == 30
    assert plan.plan_entries(plan.load_plan(run_dir)) == merged
    other_root = plan.build_plan(configs, ["preview-gpt-low"], run_dir=run_dir, calibration_root=tmp_path,
                                 episodes=[1])
    plan.merge_plan(run_dir, other_root, {})
    changed = plan.build_plan(configs, ["preview-gpt-low"], run_dir=run_dir, calibration_root=tmp_path / "x",
                              episodes=[1])
    with pytest.raises(ConfigError, match="different argv"):
        plan.merge_plan(run_dir, changed, {})


def test_unknown_arm_and_task(configs, tmp_path):
    with pytest.raises(ConfigError):
        plan.build_plan(configs, ["nope"], run_dir=tmp_path, calibration_root=tmp_path)
    with pytest.raises(ConfigError):
        plan.build_plan(configs, ["nopreview-gpt-low"], run_dir=tmp_path, calibration_root=tmp_path, tasks=["FooTask"])


def test_harness_parser_accepts_every_argv(configs, tmp_path):
    entries = plan.build_plan(configs, list(REFERENCE_TEMPLATES), run_dir=tmp_path / "r", calibration_root=tmp_path,
                              episodes=[1])
    reason = plan.validate_with_harness(entries)
    if reason:
        pytest.skip(reason)



def harness_prompt(argv: list[str], cameras: list[str]) -> str:
    """The developer prompt the harness builds for a request argv (skips the test without the harness)."""
    try:
        ensure_harness_importable()
        from policy_harness import astra
        from policy_harness.robolab_bridge.astra_setup import astra_config
        from policy_harness.robolab_bridge.options import check_harness_args, harness_parser
    except (ConfigError, ImportError) as error:
        pytest.skip(f"policy harness unavailable: {error}")
    args = harness_parser().parse_args(argv)
    check_harness_args(args)
    world_model = args.imagination == "world_model"
    config = astra_config(args, imagination_enabled=args.imagination != "none", world_model=world_model,
                          world_model_info={"cameras": cameras} if world_model else {},
                          preview_cameras=cameras if world_model else [])
    return astra.developer_prompt(config)


def test_arm_prompt_prefixes_match_the_harness(configs, tmp_path):
    """Every arm pins the sha256 prefix of the developer prompt the harness builds from its argv, for every task."""
    entries = plan.build_plan(configs, list(configs.arms), run_dir=tmp_path / "r", calibration_root=tmp_path,
                              episodes=[1])
    cameras = list(configs.models["syncworld-v2"].cameras)
    for entry in entries:
        digest = hashlib.sha256(harness_prompt(list(entry.argv), cameras).encode()).hexdigest()
        assert digest.startswith(configs.arm(entry.arm).expected_prompt_sha256_prefix), (entry.key, digest)
