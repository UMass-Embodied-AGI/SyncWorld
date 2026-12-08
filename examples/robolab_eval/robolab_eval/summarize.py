# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Summarize a run directory: outcomes, integrity, cost, previews, latency, reference comparison.

Counting rules:
- a key's outcome is the last JSON line of ``episode_results.jsonl``; ``success in (True, "True")`` = success;
  ``success: null`` = invalid (the episode never ran; listed, excluded, not a failure); no result = missing;
- first finished attempt: retries move earlier outputs to ``epNN.attempt<k>``; the earliest attempt with a
  non-null result counts (all attempts are reported);
- keys failing an integrity check are excluded from the headline and listed;
- cost: Codex usage is cumulative per session (bill the last usage of each session); Claude usage is per turn
  (sum). Every attempt's tokens count as spend; only the counted attempt's as the key's cost.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from robolab_eval import stats

_ATTEMPT_RE = re.compile(r"^(ep\d+)\.attempt(\d+)$")


# ------------------------------------------------------------------------------------------------ readers
def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def last_result(out_dir: Path) -> dict[str, Any] | None:
    try:
        lines = [line for line in (out_dir / "episode_results.jsonl").read_text().splitlines() if line.strip()]
    except OSError:
        return None
    for line in reversed(lines):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return None


def trace_path(out_dir: Path, task: str, result: dict[str, Any] | None) -> Path | None:
    name = (result or {}).get("harness_trace_name")
    if name:
        path = out_dir / task / "harness" / name / "trace.jsonl"
        if path.is_file():
            return path
    candidates = sorted((out_dir / task / "harness").glob("*/trace.jsonl")) if (out_dir / task).is_dir() else []
    return candidates[-1] if candidates else None


def read_trace(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    events = []
    try:
        handle = path.open()
    except OSError:
        return []
    with handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a trace cut mid-line by a killed worker
    return events


def attempt_dirs(out_dir: Path) -> list[tuple[str, Path]]:
    """[("attempt1", dir), ..., ("final", epNN)] in chronological order (existing dirs only)."""
    found = []
    for path in out_dir.parent.glob(f"{out_dir.name}.attempt*"):
        match = _ATTEMPT_RE.match(path.name)
        if match and match.group(1) == out_dir.name and path.is_dir():
            found.append((int(match.group(2)), path))
    out = [(f"attempt{k}", path) for k, path in sorted(found)]
    if out_dir.is_dir():
        out.append(("final", out_dir))
    return out


def leftover_dirs(out_dir: Path) -> list[Path]:
    return sorted(p for p in out_dir.parent.glob(f"{out_dir.name}.prev-*") if p.is_dir())


# ------------------------------------------------------------------------------------------------ cost
def _num(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def codex_turn_cost(usage: dict[str, Any], prices: dict[str, float]) -> float:
    inp, cached = _num(usage.get("input_tokens")), _num(usage.get("cached_input_tokens"))
    write, out = _num(usage.get("cache_write_input_tokens")), _num(usage.get("output_tokens"))
    return ((inp - cached - write) * prices["input"] + cached * prices["cached_input"] + write * prices["cache_write"]
            + out * prices["output"]) / 1e6


def claude_turn_cost(usage: dict[str, Any], prices: dict[str, float]) -> float:
    split = usage.get("cache_creation") if isinstance(usage.get("cache_creation"), dict) else None
    if split is not None and ("ephemeral_5m_input_tokens" in split or "ephemeral_1h_input_tokens" in split):
        w5, w1 = _num(split.get("ephemeral_5m_input_tokens")), _num(split.get("ephemeral_1h_input_tokens"))
    else:
        w5, w1 = _num(usage.get("cache_creation_input_tokens")), 0.0
    return (_num(usage.get("input_tokens")) * prices["input"] + w5 * prices["cache_write_5m"]
            + w1 * prices["cache_write_1h"] + _num(usage.get("cache_read_input_tokens")) * prices["cache_read"]
            + _num(usage.get("output_tokens")) * prices["output"]) / 1e6


def trace_cost(events: list[dict[str, Any]], backend: str, model: str, pricing: dict[str, Any],
               service_tier: str | None = None) -> float | None:
    """API-equivalent cost of one trace; None when the model has no price."""
    table = pricing.get(backend, {})
    key = f"{model}-fast" if service_tier == "fast" and f"{model}-fast" in table else model
    prices = table.get(key)
    if prices is None:
        return None
    turns = [e for e in events if e.get("event") == "turn" and isinstance(e.get("usage"), dict)]
    if backend == "codex":
        last: dict[str, dict[str, Any]] = {}
        for index, event in enumerate(turns):
            last[str(event.get("session_id") or f"_nosession{index}")] = event["usage"]
        return sum(codex_turn_cost(usage, prices) for usage in last.values())
    return sum(claude_turn_cost(event["usage"], prices) for event in turns)


def dir_cost(out_dir: Path, task: str, pricing: dict[str, Any]) -> float:
    args = read_json(out_dir / "harness_args.json") or {}
    events = read_trace(trace_path(out_dir, task, last_result(out_dir)))
    cost = trace_cost(events, args.get("backend") or "codex", args.get("model") or "", pricing, args.get("service_tier"))
    return cost or 0.0


def spend_so_far(run_dir: Path, pricing: dict[str, Any]) -> float:
    """Estimated spend of every episode directory (all attempts, leftovers) in a run, for the cost guard."""
    total = 0.0
    for out_dir in (run_dir / "episodes").glob("*/*/ep*"):
        if out_dir.is_dir():
            total += dir_cost(out_dir, out_dir.parent.name, pricing)
    return total


# ------------------------------------------------------------------------------------------------ per key
def argv_value(argv: list[str] | tuple[str, ...], option: str, default: Any = None) -> Any:
    tokens = list(argv)
    for index, token in enumerate(tokens):
        if token == option and index + 1 < len(tokens):
            return tokens[index + 1]
    return default


def _same_path(a: Any, b: Any) -> bool:
    if a in (None, "") or b in (None, ""):
        return a in (None, "") and b in (None, "")
    return Path(str(a)).resolve() == Path(str(b)).resolve()


def success_value(result: dict[str, Any] | None) -> bool | None:
    """True/False, or None for an invalid (never ran) result."""
    if result is None or result.get("success") is None:
        return None
    return result.get("success") in (True, "True")


@dataclass
class Attempt:
    name: str
    path: str
    success: bool | None
    has_result: bool
    steps: int | None = None
    reason: str | None = None
    wall_s: float | None = None
    cost_usd: float | None = None


@dataclass
class KeyResult:
    key: str
    label: str
    arm: str
    task: str
    episode: int
    steps_budget: int
    calibration: str
    status: str = "missing"  # success | failure | invalid | missing
    counted_attempt: str | None = None
    attempts: list[Attempt] = field(default_factory=list)
    integrity: list[str] = field(default_factory=list)
    steps: int | None = None
    reason: str | None = None
    wall_s: float | None = None
    decisions: int | None = None
    previews: int = 0
    failed_previews: int = 0
    turns: int = 0
    cost_usd: float | None = None
    spend_usd: float = 0.0
    request_s: list[float] = field(default_factory=list)
    queue_state: str | None = None
    queue_attempts: int | None = None
    queue_errors: list[str] = field(default_factory=list)
    source: str | None = None

    @property
    def counted(self) -> bool:
        return self.status in ("success", "failure") and not self.integrity


def check_integrity(entry: Any, out_dir: Path, result: dict[str, Any], events: list[dict[str, Any]],
                    expected_conditioning: dict[str, Any] | None, model_name: str | None,
                    prompt_prefix: str | None) -> list[str]:
    """Integrity problems of one finished attempt against its planned argv and the expected server."""
    from robolab_eval.servers import diff_records

    bad = []
    args = read_json(out_dir / "harness_args.json")
    if not isinstance(args, dict):
        return ["harness_args.json missing"]
    argv = entry.argv
    for field_name, option, default in (("model", "--model", None), ("backend", "--backend", "codex"),
                                        ("reasoning_effort", "--reasoning-effort", None),
                                        ("imagination", "--imagination", None)):
        want = argv_value(argv, option, default)
        if args.get(field_name) != want:
            bad.append(f"harness_args.{field_name} = {args.get(field_name)!r}, planned {want!r}")
    for field_name, option in (("world_model_registry", "--world-model-registry"),
                               ("world_model_calibration", "--world-model-calibration")):
        if not _same_path(args.get(field_name), argv_value(argv, option)):
            bad.append(f"harness_args.{field_name} = {args.get(field_name)!r}, planned {argv_value(argv, option)!r}")
    if entry.kind == "world_model":
        server = read_json(out_dir / entry.task / "world_model_server.json")
        if not isinstance(server, dict):
            bad.append("world_model_server.json missing")
        else:
            if model_name and server.get("model_name") != model_name:
                bad.append(f"server model_name {server.get('model_name')!r} != {model_name!r}")
            if server.get("action_source") != "command":
                bad.append(f"server action_source {server.get('action_source')!r} != 'command'")
            if expected_conditioning is not None:
                bad += [f"server conditioning {d}" for d in diff_records(expected_conditioning,
                                                                         server.get("conditioning") or {})]
            cal = server.get("calibration_dir")
            if entry.calibration == "clip" and (not cal or Path(str(cal)).name != entry.task):
                bad.append(f"server calibration_dir {cal!r} is not this task's clip")
            if entry.calibration == "null" and cal:
                bad.append(f"server calibration_dir {cal!r} but the task runs with null calibration")
        want_cal = 1.0 if entry.calibration == "clip" else 0.0
        for event in events:
            if event.get("event") != "imagination":
                continue
            diag = event.get("diagnostics") or {}
            if _num(diag.get("server_command")) != 1.0:
                bad.append(f"decision {event.get('decision')}: server_command {diag.get('server_command')!r} != 1")
                break
            if _num(diag.get("server_calibration")) != want_cal:
                bad.append(f"decision {event.get('decision')}: server_calibration {diag.get('server_calibration')!r} "
                           f"!= {want_cal:g}")
                break
    if prompt_prefix:
        start = next((e for e in events if e.get("event") == "episode_start"), None)
        text = (start or {}).get("developer_instructions")
        if not isinstance(text, str):
            bad.append("trace episode_start.developer_instructions missing")
        elif not hashlib.sha256(text.encode()).hexdigest().startswith(prompt_prefix):
            bad.append(f"developer prompt sha256 {hashlib.sha256(text.encode()).hexdigest()[:16]} != {prompt_prefix}")
    return bad


def evaluate_key(entry: Any, pricing: dict[str, Any], *, expected_conditioning: dict[str, Any] | None = None,
                 model_name: str | None = None, prompt_prefix: str | None = None,
                 queue_info: tuple[str, dict[str, Any]] | None = None) -> KeyResult:
    out_dir = Path(entry.output_dir)
    key = KeyResult(key=entry.key, label=entry.label, arm=entry.arm, task=entry.task, episode=entry.episode,
                    steps_budget=entry.steps, calibration=entry.calibration)
    if queue_info is not None:
        state, request = queue_info
        key.queue_state = state
        key.queue_attempts = request.get("attempts")
        key.queue_errors = [h.get("error") for h in request.get("history", []) if h.get("error")]
    counted = None
    for name, path in attempt_dirs(out_dir):
        result = last_result(path)
        args = read_json(path / "harness_args.json") or {}
        events = read_trace(trace_path(path, entry.task, result))
        cost = trace_cost(events, args.get("backend") or argv_value(entry.argv, "--backend", "codex"),
                          args.get("model") or argv_value(entry.argv, "--model", ""), pricing, args.get("service_tier"))
        attempt = Attempt(name=name, path=str(path), success=success_value(result), has_result=result is not None,
                          steps=(result or {}).get("episode_step"), reason=(result or {}).get("reason"),
                          wall_s=((result or {}).get("timing") or {}).get("wall_total_s"), cost_usd=cost)
        key.attempts.append(attempt)
        key.spend_usd += cost or 0.0
        if counted is None and attempt.success is not None:
            counted = (attempt, path, result, events)
    for path in leftover_dirs(out_dir):
        key.spend_usd += dir_cost(path, entry.task, pricing)
    if counted is None:
        invalid = next((a for a in key.attempts if a.has_result), None)
        key.status = "invalid" if invalid is not None else "missing"
        return key
    attempt, path, result, events = counted
    key.counted_attempt = attempt.name
    key.source = str(path)
    key.status = "success" if attempt.success else "failure"
    key.steps, key.reason, key.wall_s, key.cost_usd = attempt.steps, attempt.reason, attempt.wall_s, attempt.cost_usd
    key.decisions = (result.get("harness_stats") or {}).get("decisions")
    key.previews = sum(1 for e in events if e.get("event") == "imagination")
    key.failed_previews = sum(1 for e in events if e.get("event") == "imagination_failed")
    key.turns = sum(1 for e in events if e.get("event") == "turn")
    key.request_s = [float(e["diagnostics"]["request_s"]) for e in events
                     if e.get("event") == "imagination" and (e.get("diagnostics") or {}).get("request_s") is not None]
    key.integrity = check_integrity(entry, path, result, events, expected_conditioning if entry.kind == "world_model"
                                    else None, model_name if entry.kind == "world_model" else None, prompt_prefix)
    return key


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo, hi = int(index), min(int(index) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def arm_summary(keys: list[KeyResult], subsets: dict[str, str]) -> dict[str, Any]:
    counted = [k for k in keys if k.counted]
    succ = sum(1 for k in counted if k.status == "success")
    n = len(counted)
    lo, hi = stats.wilson(succ, n) if n else (None, None)
    per_task: dict[str, dict[str, int]] = {}
    for k in keys:
        row = per_task.setdefault(k.task, {"k": 0, "n": 0, "invalid": 0, "missing": 0, "integrity": 0, "retried": 0})
        if k.counted:
            row["n"] += 1
            row["k"] += k.status == "success"
        elif k.status in ("invalid", "missing"):
            row[k.status] += 1
        else:
            row["integrity"] += 1
        row["retried"] += len(k.attempts) > 1
    by_subset: dict[str, list[int]] = {}
    for task, row in per_task.items():
        tot = by_subset.setdefault(subsets.get(task, "?"), [0, 0])
        tot[0] += row["k"]
        tot[1] += row["n"]
    tiers: dict[int, list[float]] = {}
    for k in counted:
        if k.wall_s is not None:
            tiers.setdefault(k.steps_budget, []).append(float(k.wall_s) / 60.0)
    latency = [s for k in counted for s in k.request_s]
    costs = [k.cost_usd for k in counted if k.cost_usd is not None]
    return {
        "successes": succ, "n": n, "rate": succ / n if n else None, "wilson95": [lo, hi],
        "per_task": per_task, "subsets": {name: {"k": v[0], "n": v[1]} for name, v in sorted(by_subset.items())},
        "cost_counted_usd": sum(costs), "cost_per_episode_usd": (sum(costs) / len(costs)) if costs else None,
        "spend_usd": sum(k.spend_usd for k in keys),
        "previews_per_episode": statistics.fmean([k.previews for k in counted]) if counted else None,
        "failed_previews": sum(k.failed_previews for k in counted),
        "keys_with_failed_previews": [k.key for k in counted if k.failed_previews],
        "wm_request_s": {"median": _quantile(latency, 0.5), "p90": _quantile(latency, 0.9), "count": len(latency)},
        "episode_wall_min_by_steps": {str(t): {"median": _quantile(v, 0.5), "p90": _quantile(v, 0.9), "max": max(v)}
                                      for t, v in sorted(tiers.items(), reverse=True)},
        "integrity_failures": {k.key: k.integrity for k in keys if k.integrity},
        "invalid": [k.key for k in keys if k.status == "invalid"],
        "missing": [k.key for k in keys if k.status == "missing"],
        "retried": [k.key for k in keys if len(k.attempts) > 1],
        "first_attempt_counted_differs": [
            k.key for k in keys if k.counted_attempt not in (None, "final")
            and any(a.name == "final" and a.success is not None and a.success != (k.status == "success")
                    for a in k.attempts)],
    }


# ------------------------------------------------------------------------------------------------ run level
def collect(run_dir: Path, configs: Any, *, queue_index: dict[str, Any] | None = None) -> dict[str, list[KeyResult]]:
    """KeyResults per arm label for every planned key of ``run_dir``."""
    from robolab_eval.plan import load_plan, plan_entries
    from robolab_eval.servers import expected_conditioning

    data = load_plan(run_dir)
    if data is None:
        raise FileNotFoundError(f"{run_dir}/plan.json not found")
    by_label: dict[str, list[KeyResult]] = {}
    for entry in plan_entries(data):
        arm = configs.arms.get(entry.arm)
        model = configs.models.get(arm.model_config) if arm and arm.model_config else None
        cond = expected_conditioning(model) if model else None
        result = evaluate_key(
            entry, configs.pricing, expected_conditioning=cond, model_name=model.checkpoint_dirname if model else None,
            prompt_prefix=arm.expected_prompt_sha256_prefix if arm else None,
            queue_info=(queue_index or {}).get(entry.output_dir))
        by_label.setdefault(entry.label, []).append(result)
    return by_label


EPISODE_FIELDS = ("label", "task", "episode", "status", "success", "steps", "reason", "wall_s", "decisions", "previews",
                  "failed_previews", "turns", "cost_usd", "spend_usd", "attempts", "counted_attempt", "integrity",
                  "source")


def episode_row(k: KeyResult) -> dict[str, Any]:
    return {"label": k.label, "task": k.task, "episode": k.episode, "status": k.status,
            "success": {"success": 1, "failure": 0}.get(k.status, ""), "steps": k.steps, "reason": k.reason,
            "wall_s": k.wall_s, "decisions": k.decisions, "previews": k.previews, "failed_previews": k.failed_previews,
            "turns": k.turns, "cost_usd": None if k.cost_usd is None else round(k.cost_usd, 4),
            "spend_usd": round(k.spend_usd, 4), "attempts": len(k.attempts), "counted_attempt": k.counted_attempt,
            "integrity": "ok" if not k.integrity else " | ".join(k.integrity), "source": k.source}


def summarize_run(run_dir: Path, configs: Any, *, reference: dict[str, Any] | None = None,
                  queue_index: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write ``<run>/summary/{summary.json, summary.md, episodes.csv, per_task.csv}`` and return the summary."""
    by_label = collect(run_dir, configs, queue_index=queue_index)
    subsets = {t.name: t.subset for t in configs.taskset.tasks}
    run_info = read_json(run_dir / "run.json") or {}
    arms = {}
    for label, keys in by_label.items():
        arms[label] = {"arm": keys[0].arm, **arm_summary(keys, subsets)}
    summary = {
        "run_dir": str(run_dir), "taskset": configs.taskset.name, "arms": arms,
        "calibration_fallback": run_info.get("calibration_fallback", {}),
        "platform": run_info.get("platform", {}), "servers": run_info.get("servers", {}),
        "reference": reference_block(reference, by_label) if reference else None,
    }
    out = run_dir / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    with (out / "episodes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        for keys in by_label.values():
            for k in keys:
                writer.writerow(episode_row(k))
    with (out / "per_task.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "task", "subset", "successes", "n", "invalid", "missing", "integrity_failures",
                         "retried"])
        for label, info in arms.items():
            for task, row in info["per_task"].items():
                writer.writerow([label, task, subsets.get(task, ""), row["k"], row["n"], row["invalid"],
                                 row["missing"], row["integrity"], row["retried"]])
    (out / "summary.md").write_text(render_markdown(summary, configs))
    return summary


def reference_block(reference: dict[str, Any], by_label: dict[str, list[KeyResult]]) -> dict[str, Any]:
    tasks = reference["tasks"]
    block = {"tasks": tasks, "platform_default": reference.get("platform_default"),
             "policy_client": reference.get("policy_client"), "arms": {}}
    for arm_key, row in reference.get("arm", {}).items():
        block["arms"][arm_key] = {"platform": row.get("platform"),
                                "successes": row["successes"], "n": row["n"],
                                "per_task": dict(zip(tasks, zip(row["per_task_successes"], row["per_task_n"])))}
    return block


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    """Aligned pipe table (numeric columns right-aligned)."""
    cells = [[str(c) for c in header]] + [["" if c is None else str(c) for c in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
    numeric = [all(re.fullmatch(r"[-+0-9./%$]*", r[i] or "") for r in cells[1:]) for i in range(len(header))]

    def fmt(row: list[str]) -> str:
        return "| " + " | ".join(c.rjust(w) if num else c.ljust(w) for c, w, num in zip(row, widths, numeric)) + " |"

    sep = "| " + " | ".join(("-" * (w - 1) + ":") if num else "-" * w for w, num in zip(widths, numeric)) + " |"
    return [fmt(cells[0]), sep, *(fmt(r) for r in cells[1:])]


def _pct(x: float | None) -> str:
    return "" if x is None else f"{100 * x:.1f}%"


def _money(x: float | None) -> str:
    return "" if x is None else f"${x:.2f}"


def render_markdown(summary: dict[str, Any], configs: Any) -> str:
    arms = summary["arms"]
    labels = list(arms)
    lines = [f"# RoboLab evaluation summary: {Path(summary['run_dir']).name}", "",
             f"- task set: {summary['taskset']}; arms: " + ", ".join(f"{lab} ({arms[lab]['arm']})" for lab in labels)]
    if summary.get("calibration_fallback"):
        lines.append(f"- tasks run WITHOUT their calibration clip (flagged): {summary['calibration_fallback']}")
    lines += ["", "## Success per task", ""]
    rows = []
    for task in configs.taskset.tasks:
        row = [task.name, task.steps, task.subset]
        for lab in labels:
            pt = arms[lab]["per_task"].get(task.name)
            row.append(f"{pt['k']}/{pt['n']}" if pt else "")
        rows.append(row)
    for subset in configs.taskset.subsets:
        rows.append([f"subtotal {subset}", "", ""] + [
            f"{arms[lab]['subsets'].get(subset, {}).get('k', 0)}/{arms[lab]['subsets'].get(subset, {}).get('n', 0)}"
            for lab in labels])
    rows.append(["total", "", ""] + [f"{arms[lab]['successes']}/{arms[lab]['n']}" for lab in labels])
    lines += _table(["task", "steps", "subset", *labels], rows)
    lines += ["", "## Arms", ""]
    rows = []
    for lab in labels:
        a = arms[lab]
        lo, hi = a["wilson95"]
        lat = a["wm_request_s"]
        rows.append([lab, f"{a['successes']}/{a['n']}", _pct(a["rate"]),
                     f"{_pct(lo)}..{_pct(hi)}" if lo is not None else "", _money(a["cost_counted_usd"]),
                     _money(a["cost_per_episode_usd"]), _money(a["spend_usd"]),
                     "" if a["previews_per_episode"] is None else f"{a['previews_per_episode']:.1f}",
                     a["failed_previews"], "" if lat["median"] is None else f"{lat['median']:.1f}",
                     "" if lat["p90"] is None else f"{lat['p90']:.1f}"])
    lines += _table(["arm", "success", "rate", "Wilson 95%", "cost", "cost/ep", "spend (all attempts)",
                     "previews/ep", "failed previews", "WM req median s", "WM req p90 s"], rows)
    lines += ["", "Costs are API-equivalent estimates from trace usage (configs/pricing.toml).", "",
              "## Episode wall time by step budget (minutes)", ""]
    rows = []
    for lab in labels:
        for tier, w in arms[lab]["episode_wall_min_by_steps"].items():
            rows.append([lab, tier, f"{w['median']:.1f}", f"{w['p90']:.1f}", f"{w['max']:.1f}"])
    lines += _table(["arm", "steps", "median", "p90", "max"], rows) if rows else ["(no finished episodes)"]
    lines += ["", "## Integrity, invalid, missing, retried", ""]
    for lab in labels:
        a = arms[lab]
        lines.append(f"- {lab}: integrity failures {len(a['integrity_failures'])}, invalid {len(a['invalid'])}, "
                     f"missing {len(a['missing'])}, retried {len(a['retried'])}, keys with failed previews "
                     f"{len(a['keys_with_failed_previews'])}")
        for key, problems in list(a["integrity_failures"].items())[:20]:
            lines.append(f"  - {key}: {'; '.join(problems[:3])}")
        for name in ("invalid", "missing", "retried", "first_attempt_counted_differs"):
            if a[name]:
                lines.append(f"  - {name}: {', '.join(a[name][:30])}{' ...' if len(a[name]) > 30 else ''}")
    platform = summary.get("platform") or {}
    lines += ["", "## Platform", ""]
    lines += [f"- {key}: {value}" for key, value in platform.items()] or ["- (run.json has no platform block)"]
    ref = summary.get("reference")
    if ref:
        lines += ["", "## Reference results (sanity targets, not equivalence targets)", "",
                  f"Reference platform: {ref.get('platform_default')}; policy client: {ref.get('policy_client')}. "
                  "PhysX, rendering and world-model inference differ across GPU types and the public CLIs send a "
                  "different policy context, so compare only arms run on the same machine type and backend; never "
                  "pair episodes across platforms.", ""]
        rlabels = list(ref["arms"])  # arm keys
        rows = [[t] + [f"{ref['arms'][r]['per_task'][t][0]}/{ref['arms'][r]['per_task'][t][1]}" for r in rlabels]
                for t in ref["tasks"]]
        rows.append(["total"] + [f"{ref['arms'][r]['successes']}/{ref['arms'][r]['n']}" for r in rlabels])
        lines += _table(["task", *[f"{r} ({ref['arms'][r]['platform']})" for r in rlabels]], rows)
    return "\n".join(lines) + "\n"


def compare_runs(a: list[KeyResult], b: list[KeyResult]) -> dict[str, Any]:
    """Paired comparison by (task, episode) of two arms' counted keys."""
    ka = {(k.task, k.episode): k.status == "success" for k in a if k.counted}
    kb = {(k.task, k.episode): k.status == "success" for k in b if k.counted}
    return stats.compare(stats.paired_tables(ka, kb))
