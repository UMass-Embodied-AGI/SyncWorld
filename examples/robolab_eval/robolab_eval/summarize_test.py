# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Summarizer on synthetic episode directories: attempts, null success, integrity, Codex / Claude cost."""

import csv
import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from robolab_eval import plan, servers, summarize
from robolab_eval.config import CONFIG_DIR, load_all, load_reference

PROMPT = "You are a careful robot policy."
PREFIX = hashlib.sha256(PROMPT.encode()).hexdigest()[:16]
WM, NONE = "preview-gpt-low", "nopreview-opus-medium"


@pytest.fixture
def setup(tmp_path):
    configs = load_all()
    for key in (WM, NONE):
        configs.arms[key] = dataclasses.replace(configs.arms[key], expected_prompt_sha256_prefix=PREFIX)
    run_dir = tmp_path / "run_s"
    entries = plan.build_plan(configs, [WM, NONE], run_dir=run_dir, calibration_root=tmp_path / "clips",
                              tasks=["GrabABagelTask", "RubiksCubeAndBananaTask"], episodes=[1, 2])
    plan.merge_plan(run_dir, entries, {"taskset": "s15"})
    return configs, run_dir, {e.key: e for e in entries}


def _args_from_argv(argv):
    def val(opt, default=None):
        return argv[argv.index(opt) + 1] if opt in argv else default
    return {"model": val("--model"), "backend": val("--backend", "codex"), "reasoning_effort": val("--reasoning-effort"),
            "imagination": val("--imagination"), "world_model_registry": val("--world-model-registry"),
            "world_model_calibration": val("--world-model-calibration"), "service_tier": None}


def write_episode(out: Path, entry, *, success, steps=100, turns=(), imaginations=(), server=None, args=None,
                  prompt=PROMPT, failed_previews=0):
    out.mkdir(parents=True, exist_ok=True)
    (out / "harness_args.json").write_text(json.dumps(args or _args_from_argv(list(entry.argv))))
    trace_name = f"{entry.task}_0123abcd"
    row = {"success": success, "episode_step": steps, "reason": "r", "timing": {"wall_total_s": 600.0},
           "harness_stats": {"decisions": 7}, "harness_trace_name": trace_name}
    (out / "episode_results.jsonl").write_text(json.dumps({"success": None}) + "\n" + json.dumps(row) + "\n")
    trace = out / entry.task / "harness" / trace_name / "trace.jsonl"
    trace.parent.mkdir(parents=True, exist_ok=True)
    events = [{"event": "episode_start", "developer_instructions": prompt}]
    events += [{"event": "turn", "session_id": s, "usage": u} for s, u in turns]
    events += [{"event": "imagination", "decision": i, "diagnostics": {"server_command": 1.0, "server_calibration": c,
                                                                       "request_s": 40.0 + i}}
               for i, c in enumerate(imaginations)]
    events += [{"event": "imagination_failed"}] * failed_previews
    trace.write_text("\n".join(json.dumps(e) for e in events) + "\n{\"truncated")
    if server is not None:
        (out / entry.task / "world_model_server.json").write_text(json.dumps(server))


def good_server(configs, entry):
    model = configs.models["syncworld-v2"]
    cal = None if entry.calibration == "null" else f"/clips/{entry.task}"
    return {"model_name": model.checkpoint_dirname, "action_source": "command", "calibration_dir": cal,
            "conditioning": servers.expected_conditioning(model), "host": "127.0.0.1", "port": 1, "pid": 2}


CODEX_TURNS = [  # cumulative per session: only the last usage of each session is billed
    ("s1", {"input_tokens": 1000, "cached_input_tokens": 0, "cache_write_input_tokens": 0, "output_tokens": 100}),
    ("s1", {"input_tokens": 3000, "cached_input_tokens": 1000, "cache_write_input_tokens": 500, "output_tokens": 300}),
    ("s2", {"input_tokens": 2000, "cached_input_tokens": 0, "output_tokens": 200}),
]
CODEX_COST = ((3000 - 1000 - 500) * 2.0 + 1000 * 0.10 + 500 * 2.5 + 300 * 10.0 + 2000 * 2.0 + 200 * 10.0) / 1e6
CLAUDE_TURNS = [  # per turn: summed; split cache writes priced per tier, unsplit at the 5-minute rate
    ("c1", {"input_tokens": 10, "cache_creation_input_tokens": 1000, "cache_read_input_tokens": 0, "output_tokens": 50}),
    ("c1", {"input_tokens": 5, "cache_creation_input_tokens": 300, "cache_read_input_tokens": 1000, "output_tokens": 40,
            "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200}}),
]
CLAUDE_COST = (10 * 4 + 1000 * 5 + 50 * 20 + 5 * 4 + 100 * 5 + 200 * 8 + 1000 * 0.2 + 40 * 20) / 1e6


def test_summary_counts_integrity_and_cost(setup):
    configs, run_dir, entries = setup
    lab, nlab = configs.arm(WM).label, configs.arm(NONE).label
    e = entries[f"{lab}/GrabABagelTask/ep01"]
    write_episode(Path(e.output_dir), e, success=True, turns=CODEX_TURNS, imaginations=[1.0, 1.0],
                  server=good_server(configs, e))
    e = entries[f"{lab}/GrabABagelTask/ep02"]  # first finished attempt (failure) counts over the later success
    write_episode(Path(e.output_dir + ".attempt1"), e, success=False, turns=CODEX_TURNS, server=good_server(configs, e))
    write_episode(Path(e.output_dir), e, success="True", turns=CODEX_TURNS, server=good_server(configs, e))
    e = entries[f"{lab}/RubiksCubeAndBananaTask/ep01"]  # null task with clip-calibrated previews: integrity failure
    write_episode(Path(e.output_dir), e, success=True, imaginations=[1.0], server=good_server(configs, e))
    e = entries[f"{lab}/RubiksCubeAndBananaTask/ep02"]  # wrong prompt: integrity failure
    write_episode(Path(e.output_dir), e, success=False, imaginations=[0.0], server=good_server(configs, e),
                  prompt="other", failed_previews=2)
    e = entries[f"{nlab}/GrabABagelTask/ep01"]
    write_episode(Path(e.output_dir), e, success=False, turns=CLAUDE_TURNS)
    e = entries[f"{nlab}/GrabABagelTask/ep02"]  # success null = invalid, not a failure
    write_episode(Path(e.output_dir), e, success=None)
    e = entries[f"{nlab}/RubiksCubeAndBananaTask/ep01"]  # wrong effort in harness_args: integrity failure
    args = _args_from_argv(list(e.argv)) | {"reasoning_effort": "high"}
    write_episode(Path(e.output_dir), e, success=True, args=args)
    # nlab RubiksCubeAndBanana ep02: missing

    reference = load_reference(CONFIG_DIR / "reference_results.toml")
    summary = summarize.summarize_run(run_dir, configs, reference=reference)
    wm, nn = summary["arms"][lab], summary["arms"][nlab]
    assert (wm["successes"], wm["n"]) == (1, 2)
    assert wm["per_task"]["GrabABagelTask"] == {"k": 1, "n": 2, "invalid": 0, "missing": 0, "integrity": 0, "retried": 1}
    assert set(wm["integrity_failures"]) == {f"{lab}/RubiksCubeAndBananaTask/ep01", f"{lab}/RubiksCubeAndBananaTask/ep02"}
    assert any("server_calibration" in p for p in wm["integrity_failures"][f"{lab}/RubiksCubeAndBananaTask/ep01"])
    assert any("prompt" in p for p in wm["integrity_failures"][f"{lab}/RubiksCubeAndBananaTask/ep02"])
    assert wm["retried"] == [f"{lab}/GrabABagelTask/ep02"]
    assert wm["first_attempt_counted_differs"] == [f"{lab}/GrabABagelTask/ep02"]
    assert wm["cost_counted_usd"] == pytest.approx(2 * CODEX_COST)
    assert wm["spend_usd"] == pytest.approx(3 * CODEX_COST)
    assert wm["wm_request_s"]["count"] == 2 and wm["wm_request_s"]["median"] == pytest.approx(40.5)
    assert (nn["successes"], nn["n"]) == (0, 1)
    assert nn["invalid"] == [f"{nlab}/GrabABagelTask/ep02"] and nn["missing"] == [f"{nlab}/RubiksCubeAndBananaTask/ep02"]
    assert any("reasoning_effort" in p for p in nn["integrity_failures"][f"{nlab}/RubiksCubeAndBananaTask/ep01"])
    assert nn["cost_counted_usd"] == pytest.approx(CLAUDE_COST)

    out = run_dir / "summary"
    rows = list(csv.DictReader((out / "episodes.csv").open()))
    assert len(rows) == 8 and {r["status"] for r in rows} == {"success", "failure", "invalid", "missing"}
    md = (out / "summary.md").read_text()
    assert "## Reference results" in md and "never pair episodes across platforms" in md
    assert json.loads((out / "summary.json").read_text())["arms"][lab]["n"] == 2
    per_task = list(csv.reader((out / "per_task.csv").open()))
    assert per_task[0][:5] == ["label", "task", "subset", "successes", "n"] and len(per_task) == 5


def test_server_conditioning_mismatch_is_integrity_failure(setup):
    configs, run_dir, entries = setup
    lab = configs.arm(WM).label
    e = entries[f"{lab}/GrabABagelTask/ep01"]
    server = good_server(configs, e)
    server["conditioning"]["sampling"] = [5.0, "all", 20, 5.0, 0]
    write_episode(Path(e.output_dir), e, success=True, imaginations=[1.0], server=server)
    key = summarize.evaluate_key(e, configs.pricing, expected_conditioning=servers.expected_conditioning(
        configs.models["syncworld-v2"]), model_name="SyncWorld", prompt_prefix=PREFIX)
    assert key.status == "success" and not key.counted
    assert any("sampling" in p for p in key.integrity)


def test_codex_fast_tier_and_unknown_model():
    events = [{"event": "turn", "session_id": "a", "usage": {"input_tokens": 1_000_000, "output_tokens": 0}}]
    pricing = load_all().pricing
    assert summarize.trace_cost(events, "codex", "gpt-6.1-sol", pricing) == pytest.approx(2.0)
    assert summarize.trace_cost(events, "codex", "gpt-6.1-sol", pricing, "fast") == pytest.approx(4.0)
    assert summarize.trace_cost(events, "codex", "unknown-model", pricing) is None


def test_compare_runs_pairs_by_task_episode(setup):
    k = summarize.KeyResult
    a = [k("x/T/ep01", "x", "a", "T", 1, 450, "clip", status="success"),
         k("x/T/ep02", "x", "a", "T", 2, 450, "clip", status="failure")]
    b = [k("y/T/ep01", "y", "b", "T", 1, 450, "null", status="failure"),
         k("y/T/ep03", "y", "b", "T", 3, 450, "null", status="success")]
    res = summarize.compare_runs(a, b)
    assert (res["a"], res["b"], res["n"]) == (1, 0, 1)
