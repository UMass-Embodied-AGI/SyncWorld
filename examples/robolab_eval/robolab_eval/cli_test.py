# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CLI commands that need no GPU, Isaac Sim, server or policy CLI: plan, calibrate --dry-run, summarize, archive, status
and compare."""

import json
import os
import tarfile

from robolab_eval import cli
from robolab_eval.plan_test import harness_prompt


def _site(tmp_path):
    site = tmp_path / "site.toml"
    site.write_text(f'calibration_root = "{tmp_path / "clips"}"\nruns_root = "{tmp_path / "runs"}"\n'
                    'worker_gpus = [0]\nserver_gpus = [0]\nworkers_per_gpu = 1\n')
    return site


def test_plan_and_summarize_commands(tmp_path, capsys):
    site = _site(tmp_path)
    code = cli.main(["plan", "--site", str(site), "--arm", "nopreview-gpt-low", "--arm", "preview-gpt-medium",
                     "--episodes", "172", "--tasks", "GrabABagelTask,RubiksCubeAndBananaTask", "--run-dir", "smoke1"])
    assert code == 0
    run_dir = tmp_path / "runs" / "smoke1"
    data = json.loads((run_dir / "plan.json").read_text())
    assert len(data["entries"]) == 4 and data["entries"][0]["task"] == "RubiksCubeAndBananaTask"
    assert all(e["output_dir"].endswith("ep172") for e in data["entries"])
    assert cli.main(["summarize", "--site", str(site), "--run-dir", "smoke1"]) == 0
    summary = json.loads((run_dir / "summary" / "summary.json").read_text())
    assert all(arm["n"] == 0 and len(arm["missing"]) == 2 for arm in summary["arms"].values())
    capsys.readouterr()


def test_non_neutral_run_dir_is_refused(tmp_path, capsys):
    site = _site(tmp_path)
    code = cli.main(["plan", "--site", str(site), "--arm", "nopreview-gpt-low", "--run-dir", str(tmp_path / "wm_runs" / "a")])
    assert code == 2 and "not condition-neutral" in capsys.readouterr().err
    code = cli.main(["plan", "--site", str(site), "--arm", "nopreview-gpt-low", "--episodes", "1", "--allow-non-neutral-paths",
                     "--run-dir", str(tmp_path / "wm_runs" / "a")])
    assert code == 0


def test_calibrate_dry_run_never_records_null_tasks(tmp_path, capsys):
    site = _site(tmp_path)
    code = cli.main(["calibrate", "--site", str(site), "--dry-run", "--tasks", "GrabABagelTask,RubiksCubeAndBananaTask"])
    out = capsys.readouterr().out
    assert code == 0 and "GrabABagelTask" in out and "would-record" in out
    assert "RubiksCubeAndBananaTask" not in out


def test_archive_excludes_credentials_and_symlinks(tmp_path):
    run_dir = tmp_path / "runs" / "r1"
    ep = run_dir / "episodes" / "arm_x" / "GrabABagelTask" / "ep01"
    (ep / "codex_home").mkdir(parents=True)
    secret = tmp_path / "auth.json"
    secret.write_text("SECRET")
    os.symlink(secret, ep / "codex_home" / "auth.json")
    os.symlink(secret, ep / "linked.json")
    (ep / "episode_results.jsonl").write_text("{}\n")
    (ep / "GrabABagelTask").mkdir()
    (ep / "GrabABagelTask" / "video.mp4").write_bytes(b"0")
    (run_dir / "registry").mkdir()
    (run_dir / "registry" / "sw_g0.json").write_text('{"token": "t"}')
    (run_dir / "episodes" / "arm_x" / "robot_assets").mkdir()
    (run_dir / "episodes" / "arm_x" / "robot_assets" / "robot.usd").write_bytes(b"0")
    (ep / "claude_workdir").mkdir()
    (ep / "claude_workdir" / "x.txt").write_text("x")
    (ep.parent / "ep01.attempt1").mkdir()
    (ep.parent / "ep01.attempt1" / "episode_results.jsonl").write_text("{}\n")
    out = tmp_path / "a.tar"
    assert cli.main(["archive", "--run-dir", str(run_dir), "--out", str(out)]) == 0
    names = tarfile.open(out).getnames()
    assert "r1/episodes/arm_x/GrabABagelTask/ep01/episode_results.jsonl" in names
    assert "r1/episodes/arm_x/GrabABagelTask/ep01.attempt1/episode_results.jsonl" in names
    assert not any(n.endswith((".mp4", "auth.json", "linked.json", "robot.usd", "x.txt")) or "registry" in n
                   for n in names)
    assert cli.main(["archive", "--run-dir", str(run_dir), "--out", str(tmp_path / "b.tar"), "--include-videos"]) == 0
    assert any(n.endswith(".mp4") for n in tarfile.open(tmp_path / "b.tar").getnames())
    assert cli.main(["archive", "--run-dir", str(run_dir), "--out", str(run_dir / "inside.tar")]) == 2


def test_help_lists_every_command(capsys):
    parser = cli.build_parser()
    text = parser.format_help()
    for command in cli.COMMANDS:
        assert command in text


def test_status_and_compare_commands(tmp_path, capsys):
    import pytest

    from robolab_eval.config import ConfigError, ensure_harness_importable

    try:
        ensure_harness_importable()
    except ConfigError as error:
        pytest.skip(str(error))
    site = _site(tmp_path)
    assert cli.main(["plan", "--site", str(site), "--arm", "nopreview-gpt-low", "--arm", "nopreview-gpt-medium", "--episodes", "1-2",
                     "--tasks", "GrabABagelTask", "--run-dir", "cmp1"]) == 0
    run_dir = tmp_path / "runs" / "cmp1"
    data = json.loads((run_dir / "plan.json").read_text())
    for entry in data["entries"]:
        out = tmp_path / "runs" / "cmp1" / "episodes" / entry["label"] / entry["task"] / f"ep{entry['episode']:02d}"
        trace = out / entry["task"] / "harness" / "t0" / "trace.jsonl"  # the prompt the integrity check hashes
        trace.parent.mkdir(parents=True)
        prompt = harness_prompt(entry["argv"], [])
        trace.write_text(json.dumps({"event": "episode_start", "developer_instructions": prompt}) + "\n")
        win = entry["arm"] == "nopreview-gpt-medium" or entry["episode"] == 1
        (out / "episode_results.jsonl").write_text(json.dumps({"success": win, "episode_step": 3,
                                                               "harness_trace_name": "t0"}) + "\n")
        args = {"model": "gpt-6.1-sol", "backend": "codex", "imagination": "none",
                "reasoning_effort": "low" if entry["arm"] == "nopreview-gpt-low" else "medium",
                "world_model_registry": None, "world_model_calibration": None}
        (out / "harness_args.json").write_text(json.dumps(args))
    capsys.readouterr()
    assert cli.main(["status", "--site", str(site), "--run-dir", "cmp1"]) == 0
    assert "4 planned keys" in capsys.readouterr().out
    assert cli.main(["compare", "--site", str(site), "--run-dir", "cmp1", "--arm", "nopreview-gpt-low", "--arm",
                     "nopreview-gpt-medium"]) == 0
    out = capsys.readouterr().out
    assert "1/2 vs 2/2 on 2 paired keys" in out and "MH-RD -50.0 pts" in out
