# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The developer prompts and logged configurations of the six evaluated arm templates.

The world-model arms (codex low / medium, claude medium) and the no-preview arms (same three policies) must build the
reference evaluation's developer prompts byte for byte and log the same configuration record, for every task and with or
without a calibration root. tests/data holds the reference prompts as the reference runs logged them, and the
configuration record (the ``AstraConfig`` fields) each arm logs."""

import hashlib
import json
from pathlib import Path

import pytest
from policy_harness import astra
from policy_harness.robolab_bridge.astra_setup import astra_config
from policy_harness.robolab_bridge.options import check_harness_args, harness_parser

pytestmark = [pytest.mark.level(0), pytest.mark.gpus(0)]

DATA = Path(__file__).resolve().parent / "data"
CAMERAS = ["over_shoulder_left_camera", "over_shoulder_right_camera", "wrist_cam"]
TASKS = [
    "BananaThenRubiksCubeTask", "ClampInRightBinTask", "FoodPacking1BoxesTask", "PutBowlOnShelfTopTask",
    "RubiksCubeAndBananaTask", "MarkerInMugTask", "TakeMeasuringSpoonOutTask", "GrabABagelTask",
    "LargerObjectRaisinBoxInBinTask", "MustardInLeftBinTask", "MustardInRightBinTask", "PickUpBluePitcherTask",
    "PickUpGreenObjectTask", "WhiteMugInCenterOfTableTask", "BowlStackingLeftOnRightTask",
]
# kind -> (prompt length, sha256 of the prompt)
PROMPTS = {
    "world_model": (10599, "6da1516c8b9e4123045163f482c3750d567da8a90f2fe8f753199d32b39afe04"),
    "none": (6620, "39f57c5b79fcfcefa89f431cca8cf72b7527dd1b708cc1b33ce562f41274579a"),
}
# (kind, backend, model, effort)
ARMS = [
    ("world_model", "codex", "gpt-6.1-sol", "low"),
    ("world_model", "claude", "claude-opus-5-5", "medium"),
    ("world_model", "codex", "gpt-6.1-sol", "medium"),
    ("none", "codex", "gpt-6.1-sol", "low"),
    ("none", "codex", "gpt-6.1-sol", "medium"),
    ("none", "claude", "claude-opus-5-5", "medium"),
]


def arm_argv(kind, backend, model, effort, task, calibration):
    """The evaluated argv template (token order as the orchestrator builds it)."""
    policy = (["--backend", "claude"] if backend == "claude" else []) + ["--model", model, "--reasoning-effort", effort]
    tail = ["--gripper-fix", "uninstance", "--astra-gripper-state", "--neutral-trace-names",
            "--output-dir", f"/data/outputs/arm/{task}/ep01", "--num-runs", "1"]
    if kind == "none":
        return ["--task", task, "--imagination", "none", "--cameras", *CAMERAS, *policy, *tail]
    calib = ["--world-model-calibration", "/data/calibration"] if calibration else []
    return ["--task", task, "--imagination", "world_model", "--world-model-registry", "/data/registry", *calib,
            "--max-imaginations-per-decision", "2", "--max-imaginations-per-phase", "8", "--astra-preview-budget-note",
            "--astra-preview-rows", "16", "--astra-wm-alignment", "--astra-reposition-after-rejection", "1",
            "--astra-preview-zoom", "240", "--cameras", *CAMERAS, *policy, *tail]


def build(argv):
    args = harness_parser().parse_args(argv)
    check_harness_args(args)
    world_model = args.imagination == "world_model"
    config = astra_config(args, imagination_enabled=args.imagination != "none", world_model=world_model,
                          world_model_info={"cameras": CAMERAS} if world_model else {},
                          preview_cameras=CAMERAS if world_model else [])
    return args, config


def cases():
    for arm in ARMS:
        for task in TASKS:
            yield (*arm, task, arm[0] == "world_model" and task != "RubiksCubeAndBananaTask")
        if arm[0] == "world_model":
            yield (*arm, "RubiksCubeAndBananaTask", True)


def test_fixtures_are_the_reference_prompts():
    for kind, (length, digest) in PROMPTS.items():
        text = (DATA / f"{kind}_arm_developer_prompt.txt").read_text()
        assert len(text) == length, kind
        assert hashlib.sha256(text.encode()).hexdigest() == digest, kind


@pytest.mark.parametrize(("kind", "backend", "model", "effort", "task", "calibration"), list(cases()))
def test_arm_builds_the_reference_prompt_and_config(kind, backend, model, effort, task, calibration):
    args, config = build(arm_argv(kind, backend, model, effort, task, calibration))
    assert args.backend == backend and args.model == model and args.reasoning_effort == effort
    prompt = astra.developer_prompt(config)
    length, digest = PROMPTS[kind]
    assert len(prompt) == length
    assert hashlib.sha256(prompt.encode()).hexdigest() == digest
    assert prompt == (DATA / f"{kind}_arm_developer_prompt.txt").read_text()
    logged = json.loads(json.dumps(astra.config_record(config)))
    assert logged == json.loads((DATA / f"{kind}_arm_config_record.json").read_text())
