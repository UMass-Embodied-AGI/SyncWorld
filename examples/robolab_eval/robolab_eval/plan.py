# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Plan: arms x task set x episodes -> one harness request (argv) per key, in submission order."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from robolab_eval import hygiene
from robolab_eval.config import Arm, ConfigError, Configs, TaskSet, ensure_harness_importable

PLAN_VERSION = 1


@dataclass(frozen=True)
class Entry:
    key: str  # "<label>/<Task>/epNN"
    arm: str
    label: str
    kind: str
    task: str
    episode: int
    steps: int
    calibration: str  # effective mode for this key: "clip" | "null"
    output_dir: str
    argv: tuple[str, ...]
    max_minutes: float
    max_attempts: int

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["argv"] = list(self.argv)
        return data

    @staticmethod
    def from_json(data: dict[str, Any]) -> Entry:
        return Entry(**{**data, "argv": tuple(data["argv"])})


def parse_episodes(text: str | None, taskset: TaskSet) -> list[int]:
    """'1-10', '172', '1,3,5', a mix ('1-3,7') or 'smoke' (the task set's smoke episode); None = the default range."""
    if text is None or text == "":
        return taskset.default_episodes
    if text == "smoke":
        return [taskset.smoke_episode]
    episodes: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        try:
            if "-" in part:
                lo, hi = (int(x) for x in part.split("-", 1))
                if lo > hi:
                    raise ValueError
                episodes.update(range(lo, hi + 1))
            elif part:
                episodes.add(int(part))
        except ValueError as error:
            raise ConfigError(f"bad episode selector {part!r} in {text!r}") from error
    if not episodes or min(episodes) < 1 or max(episodes) > 999:
        raise ConfigError(f"episodes must be in 1..999, got {text!r}")
    return sorted(episodes)


def render_argv(arm: Arm, *, task: str, calibration: str, registry: str, calibration_root: str,
                output_dir: str) -> list[str]:
    """Fill the arm's template; the result is the reference runs' argv (pinned in plan_test.py)."""
    values = {"{task}": task, "{registry}": registry, "{calibration}": calibration_root, "{output_dir}": output_dir,
              "{model}": arm.model, "{effort}": arm.effort}
    argv: list[str] = []
    for token in arm.template:
        if token == "{calibration_pair}":
            if calibration == "clip":
                argv += ["--world-model-calibration", calibration_root]
        elif token == "{backend_pair}":
            if arm.backend != "codex":
                argv += ["--backend", arm.backend]
        else:
            argv.append(values.get(token, token))
    return argv


def calibration_modes(configs: Configs, override: str = "config") -> dict[str, str]:
    if override not in ("config", "clip", "null"):
        raise ConfigError(f"--calibration-override must be config, clip or null, got {override!r}")
    return {t.name: (t.calibration if override == "config" else override) for t in configs.taskset.tasks}


def build_plan(configs: Configs, arm_keys: list[str], *, run_dir: Path, calibration_root: Path,
               tasks: list[str] | None = None, episodes: list[int] | None = None,
               modes: dict[str, str] | None = None, registry: Path | None = None) -> list[Entry]:
    taskset = configs.taskset
    selected = [taskset.task(name) for name in tasks] if tasks else list(taskset.tasks)
    episodes = episodes or taskset.default_episodes
    modes = modes or calibration_modes(configs)
    run_dir = run_dir.resolve()
    registry = str((registry or run_dir / "registry").resolve())
    calib = str(calibration_root.resolve())
    arms = [configs.arm(key) for key in dict.fromkeys(arm_keys)]
    if not arms:
        raise ConfigError("select at least one --arm")
    for arm in arms:
        hygiene.check_label(arm.label)
    entries = []
    for arm in arms:
        for task in selected:
            mode = modes[task.name] if arm.kind == "world_model" else "null"
            for ep in episodes:
                out = run_dir / "episodes" / arm.label / task.name / f"ep{ep:02d}"
                argv = render_argv(arm, task=task.name, calibration=mode, registry=registry,
                                   calibration_root=calib, output_dir=str(out))
                entries.append((
                    (-task.steps, task.name, ep, arm.label),
                    Entry(key=f"{arm.label}/{task.name}/ep{ep:02d}", arm=arm.key, label=arm.label, kind=arm.kind,
                          task=task.name, episode=ep, steps=task.steps, calibration=mode, output_dir=str(out),
                          argv=tuple(argv), max_minutes=float(task.max_minutes), max_attempts=taskset.max_attempts),
                ))
    entries.sort(key=lambda item: item[0])
    return [entry for _, entry in entries]


def validate_with_harness(entries: list[Entry]) -> str | None:
    """Parse every argv with the policy harness parser; returns a skip reason when the harness is absent."""
    try:
        ensure_harness_importable()
    except ConfigError as error:
        return f"{error}; argv not parsed"
    from policy_harness.robolab_bridge.options import check_harness_args, harness_parser

    parser = harness_parser()
    for entry in entries:
        try:
            check_harness_args(parser.parse_args(list(entry.argv)))
        except SystemExit as error:
            raise ConfigError(f"{entry.key}: the harness rejects the argv (exit {error.code})") from error
    return None


def plan_path(run_dir: Path) -> Path:
    return run_dir / "plan.json"


def load_plan(run_dir: Path) -> dict[str, Any] | None:
    path = plan_path(run_dir)
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if data.get("version") != PLAN_VERSION:
        raise ConfigError(f"{path}: unsupported plan version {data.get('version')!r}")
    return data


def plan_entries(data: dict[str, Any]) -> list[Entry]:
    return [Entry.from_json(item) for item in data["entries"]]


def merge_plan(run_dir: Path, entries: list[Entry], meta: dict[str, Any]) -> list[Entry]:
    """Write plan.json; keys already planned must keep their argv (a resumed run may only add keys)."""
    old = load_plan(run_dir)
    merged: dict[str, Entry] = {}
    if old is not None:
        for entry in plan_entries(old):
            merged[entry.key] = entry
    for entry in entries:
        previous = merged.get(entry.key)
        if previous is not None and previous != entry:
            diff = [f for f in ("argv", "calibration", "output_dir", "max_minutes", "max_attempts")
                    if getattr(previous, f) != getattr(entry, f)]
            raise ConfigError(
                f"{entry.key} is already planned in {plan_path(run_dir)} with a different {', '.join(diff)}; "
                "use a new run directory (or the same selectors and overrides as before)"
            )
        merged.setdefault(entry.key, entry)
    ordered = sorted(merged.values(), key=lambda e: (-e.steps, e.task, e.episode, e.label))
    data = {
        "version": PLAN_VERSION,
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **meta,
        "order": "(-steps, task, episode, arm label)",
        "entries": [entry.to_json() for entry in ordered],
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp = plan_path(run_dir).with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, plan_path(run_dir))
    return ordered
