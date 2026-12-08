# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Load and validate the TOML configs (task set, arms, models, pricing, reference results, site)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomllib

COMPONENT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = COMPONENT_ROOT / "configs"
REPO_ROOT = COMPONENT_ROOT.parent.parent
HARNESS_PACKAGE_DIR = COMPONENT_ROOT / "policy_harness"
SCRIPTS_DIR = COMPONENT_ROOT / "scripts"  # Isaac-env entry points: serve_robolab.py, record_calibration.py, ...
CALIBRATION_MODES = ("clip", "null")
ARM_KINDS = ("world_model", "none")
BACKENDS = ("codex", "claude")
EFFORTS = ("low", "medium", "high", "xhigh")
_TASK_RE = re.compile(r"^[A-Za-z0-9_]+Task$")
_HEX_RE = re.compile(r"^[0-9a-f]*$")


class ConfigError(ValueError):
    """A config file is missing, malformed or inconsistent."""


def load_toml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError as error:
        raise ConfigError(f"config file not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path}: invalid TOML: {error}") from error


def _req(table: dict[str, Any], key: str, kind: type | tuple[type, ...], where: str) -> Any:
    if key not in table:
        raise ConfigError(f"{where}: missing key {key!r}")
    value = table[key]
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ConfigError(f"{where}: key {key!r} must be {getattr(kind, '__name__', kind)}, got {value!r}")
    return value


def _unknown(table: dict[str, Any], allowed: set[str], where: str) -> None:
    extra = sorted(set(table) - allowed)
    if extra:
        raise ConfigError(f"{where}: unknown key(s) {extra}")


# ------------------------------------------------------------------------------------------------ task set
@dataclass(frozen=True)
class Task:
    name: str
    steps: int
    max_minutes: int
    calibration: str
    subset: str


@dataclass(frozen=True)
class TaskSet:
    name: str
    episodes: tuple[int, int]
    smoke_episode: int
    max_attempts: int
    subsets: tuple[str, ...]
    tasks: tuple[Task, ...]

    def task(self, name: str) -> Task:
        for task in self.tasks:
            if task.name == name:
                return task
        raise ConfigError(f"task {name!r} is not in task set {self.name!r}")

    @property
    def default_episodes(self) -> list[int]:
        return list(range(self.episodes[0], self.episodes[1] + 1))


def load_taskset(path: str | Path) -> TaskSet:
    data = load_toml(path)
    where = str(path)
    _unknown(data, {"name", "episodes", "smoke_episode", "max_attempts", "subsets", "task"}, where)
    episodes = _req(data, "episodes", list, where)
    if len(episodes) != 2 or not all(isinstance(e, int) for e in episodes) or not 1 <= episodes[0] <= episodes[1]:
        raise ConfigError(f"{where}: episodes must be [first, last] with 1 <= first <= last, got {episodes!r}")
    subsets = tuple(_req(data, "subsets", list, where))
    tasks, seen = [], set()
    for index, row in enumerate(_req(data, "task", list, where)):
        here = f"{where} [[task]] #{index + 1}"
        _unknown(row, {"name", "steps", "max_minutes", "calibration", "subset"}, here)
        task = Task(
            name=_req(row, "name", str, here),
            steps=_req(row, "steps", int, here),
            max_minutes=_req(row, "max_minutes", int, here),
            calibration=_req(row, "calibration", str, here),
            subset=_req(row, "subset", str, here),
        )
        if not _TASK_RE.match(task.name):
            raise ConfigError(f"{here}: task name {task.name!r} must look like <Name>Task")
        if task.name in seen:
            raise ConfigError(f"{here}: duplicate task {task.name!r}")
        seen.add(task.name)
        if task.calibration not in CALIBRATION_MODES:
            raise ConfigError(f"{here}: calibration must be one of {CALIBRATION_MODES}, got {task.calibration!r}")
        if task.subset not in subsets:
            raise ConfigError(f"{here}: subset {task.subset!r} is not in subsets {list(subsets)}")
        if task.steps <= 0 or task.max_minutes != max(60, task.steps * 9 // 60):
            raise ConfigError(f"{here}: max_minutes must be max(60, steps*9//60) = {max(60, task.steps * 9 // 60)}")
        tasks.append(task)
    if not tasks:
        raise ConfigError(f"{where}: no [[task]] entries")
    max_attempts = _req(data, "max_attempts", int, where)
    if max_attempts < 1:
        raise ConfigError(f"{where}: max_attempts must be >= 1")
    return TaskSet(
        name=_req(data, "name", str, where),
        episodes=(episodes[0], episodes[1]),
        smoke_episode=_req(data, "smoke_episode", int, where),
        max_attempts=max_attempts,
        subsets=subsets,
        tasks=tuple(tasks),
    )


# ------------------------------------------------------------------------------------------------ arms
PLACEHOLDERS = ("{task}", "{registry}", "{calibration}", "{output_dir}", "{model}", "{effort}")
PAIR_PLACEHOLDERS = ("{calibration_pair}", "{backend_pair}")


@dataclass(frozen=True)
class Arm:
    key: str
    label: str
    kind: str
    backend: str
    model: str
    effort: str
    model_config: str | None
    template: tuple[str, ...]
    expected_prompt_sha256_prefix: str | None = None


def _check_template(name: str, tokens: list[Any], where: str) -> tuple[str, ...]:
    if not tokens or not all(isinstance(t, str) for t in tokens):
        raise ConfigError(f"{where}: template {name!r} must be a non-empty list of strings")
    for token in tokens:
        if "{" in token and token not in PLACEHOLDERS + PAIR_PLACEHOLDERS:
            raise ConfigError(f"{where}: template {name!r} has an unknown placeholder {token!r}")
    for needed in ("{task}", "{output_dir}", "{model}", "{effort}", "{backend_pair}"):
        if tokens.count(needed) != 1:
            raise ConfigError(f"{where}: template {name!r} must contain {needed} exactly once")
    if name == "world_model":
        for needed in ("{registry}", "{calibration_pair}"):
            if tokens.count(needed) != 1:
                raise ConfigError(f"{where}: template {name!r} must contain {needed} exactly once")
    elif "{registry}" in tokens or "{calibration_pair}" in tokens:
        raise ConfigError(f"{where}: template {name!r} must not reference the world model")
    return tuple(tokens)


def load_arms(path: str | Path, model_names: set[str] | None = None) -> dict[str, Arm]:
    data = load_toml(path)
    where = str(path)
    _unknown(data, {"templates", "arm"}, where)
    raw_templates = _req(data, "templates", dict, where)
    templates = {kind: _check_template(kind, raw_templates.get(kind, []), where) for kind in ARM_KINDS}
    arms: dict[str, Arm] = {}
    labels: set[str] = set()
    for index, row in enumerate(_req(data, "arm", list, where)):
        here = f"{where} [[arm]] #{index + 1}"
        allowed = {"key", "label", "kind", "backend", "model", "effort", "model_config", "expected_prompt_sha256_prefix"}
        _unknown(row, allowed, here)
        kind = _req(row, "kind", str, here)
        if kind not in ARM_KINDS:
            raise ConfigError(f"{here}: kind must be one of {ARM_KINDS}")
        model_config = row.get("model_config")
        if kind == "world_model":
            model_config = _req(row, "model_config", str, here)
            if model_names is not None and model_config not in model_names:
                raise ConfigError(f"{here}: model_config {model_config!r} is not defined in models.toml")
        elif model_config is not None:
            raise ConfigError(f"{here}: a 'none' arm has no model_config")
        prefix = row.get("expected_prompt_sha256_prefix")
        if prefix is not None and (not isinstance(prefix, str) or not prefix or not _HEX_RE.match(prefix)):
            raise ConfigError(f"{here}: expected_prompt_sha256_prefix must be lowercase hex")
        arm = Arm(
            key=_req(row, "key", str, here),
            label=_req(row, "label", str, here),
            kind=kind,
            backend=_req(row, "backend", str, here),
            model=_req(row, "model", str, here),
            effort=_req(row, "effort", str, here),
            model_config=model_config,
            template=templates[kind],
            expected_prompt_sha256_prefix=prefix,
        )
        if arm.backend not in BACKENDS:
            raise ConfigError(f"{here}: backend must be one of {BACKENDS}")
        if arm.effort not in EFFORTS:
            raise ConfigError(f"{here}: effort must be one of {EFFORTS}")
        if arm.key in arms or arm.label in labels:
            raise ConfigError(f"{here}: duplicate key {arm.key!r} or label {arm.label!r}")
        arms[arm.key] = arm
        labels.add(arm.label)
    return arms


# ------------------------------------------------------------------------------------------------ models
@dataclass(frozen=True)
class ModelConfig:
    name: str
    checkpoint_dirname: str
    action_source: str
    command_calibration: str
    seed: int
    num_steps: int
    cameras: tuple[str, ...]
    expected_conditioning: dict[str, Any]
    expected_registry: dict[str, Any]
    checkpoint_files: tuple[dict[str, Any], ...]  # {"path", "size" (int or "" = unpinned), "sha256"}


def load_models(path: str | Path) -> tuple[dict[str, ModelConfig], dict[str, Any]]:
    """Model configs by name and the asset manifests (``assets`` table)."""
    data = load_toml(path)
    where = str(path)
    _unknown(data, {"model", "assets"}, where)
    models = {}
    for name, row in _req(data, "model", dict, where).items():
        here = f"{where} [model.{name}]"
        _unknown(
            row,
            {"checkpoint_dirname", "action_source", "command_calibration", "seed", "num_steps", "cameras",
             "expected_conditioning", "expected_registry", "checkpoint"},
            here,
        )
        ckpt = _req(row, "checkpoint", dict, here)
        _unknown(ckpt, {"source", "files"}, f"{here}.checkpoint")
        files = _req(ckpt, "files", list, f"{here}.checkpoint")
        for entry in files:
            _req(entry, "path", str, f"{here}.checkpoint")
            if not isinstance(entry.get("size", ""), int) and entry.get("size", "") != "":
                raise ConfigError(f"{here}.checkpoint: size of {entry['path']!r} must be an integer or \"\"")
        cond = _req(row, "expected_conditioning", dict, here)
        for key in ("tier", "canvas_wh", "slots", "roles", "caption", "history", "calibration", "action", "sampling",
                    "pred_frames", "fps", "commands"):
            if key not in cond:
                raise ConfigError(f"{here}.expected_conditioning: missing key {key!r}")
        models[name] = ModelConfig(
            name=name,
            checkpoint_dirname=_req(row, "checkpoint_dirname", str, here),
            action_source=_req(row, "action_source", str, here),
            command_calibration=_req(row, "command_calibration", str, here),
            seed=_req(row, "seed", int, here),
            num_steps=_req(row, "num_steps", int, here),
            cameras=tuple(_req(row, "cameras", list, here)),
            expected_conditioning=cond,
            expected_registry=_req(row, "expected_registry", dict, here),
            checkpoint_files=tuple(files),
        )
        if models[name].action_source != "command":
            raise ConfigError(f"{here}: only action_source = 'command' is supported")
        if models[name].command_calibration not in CALIBRATION_MODES:
            raise ConfigError(f"{here}: command_calibration must be one of {CALIBRATION_MODES}")
    assets = _req(data, "assets", dict, where)
    _unknown(assets, {"vae", "qwen"}, f"{where} [assets]")
    for name in ("vae", "qwen"):
        _req(assets, name, dict, f"{where} [assets]")
    for entry in _req(assets["qwen"], "files", list, f"{where} [assets.qwen]"):
        for key, kind in (("path", str), ("size", int), ("md5", str)):
            _req(entry, key, kind, f"{where} [assets.qwen]")
    _req(assets["vae"], "size", int, f"{where} [assets.vae]")
    _req(assets["vae"], "sha256", str, f"{where} [assets.vae]")
    return models, assets


# ------------------------------------------------------------------------------------------------ pricing
CODEX_PRICE_KEYS = ("input", "cached_input", "cache_write", "output")
CLAUDE_PRICE_KEYS = ("input", "cache_write_5m", "cache_write_1h", "cache_read", "output")


def load_pricing(path: str | Path) -> dict[str, dict[str, dict[str, float]]]:
    data = load_toml(path)
    where = str(path)
    _unknown(data, {"codex", "claude"}, where)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for backend, keys in (("codex", CODEX_PRICE_KEYS), ("claude", CLAUDE_PRICE_KEYS)):
        out[backend] = {}
        for model, row in _req(data, backend, dict, where).items():
            here = f"{where} [{backend}.{model}]"
            _unknown(row, set(keys), here)
            prices = {key: _req(row, key, float, here) for key in keys}
            if any(value < 0 for value in prices.values()):
                raise ConfigError(f"{here}: prices must be >= 0")
            out[backend][model] = prices
    return out


# ------------------------------------------------------------------------------------------------ reference
def load_reference(path: str | Path) -> dict[str, Any]:
    data = load_toml(path)
    where = str(path)
    tasks = _req(data, "tasks", list, where)
    for arm, row in _req(data, "arm", dict, where).items():
        here = f"{where} [arm.{arm}]"
        succ = _req(row, "per_task_successes", list, here)
        ns = _req(row, "per_task_n", list, here)
        if len(succ) != len(tasks) or len(ns) != len(tasks):
            raise ConfigError(f"{here}: per-task lists must have {len(tasks)} entries")
        if any(not 0 <= s <= n for s, n in zip(succ, ns)):
            raise ConfigError(f"{here}: a per-task success count exceeds its n")
        if sum(succ) != _req(row, "successes", int, here) or sum(ns) != _req(row, "n", int, here):
            raise ConfigError(f"{here}: totals do not match the per-task lists")
    return data


# ------------------------------------------------------------------------------------------------ site
SITE_PATH_KEYS = (
    "isaac_python", "syncworld_python", "robolab_dir", "checkpoints_dir", "vae_path", "qwen_assets_dir",
    "calibration_root", "runs_root",
)
# base_config_dir: only for a raw training DCP checkpoint (holds model/config.json); exported checkpoints carry it.
SITE_OPTIONAL_PATH_KEYS = ("omni_config_path", "codex_bin", "claude_bin", "base_config_dir")
SITE_GPU_KEYS = ("server_gpus", "worker_gpus")


@dataclass
class Site:
    values: dict[str, Any] = field(default_factory=dict)
    source: str = "<none>"

    def path(self, key: str) -> Path:
        value = self.values.get(key)
        if value in (None, ""):
            raise ConfigError(f"site config ({self.source}): {key} is not set (set it in the site TOML or pass --{key.replace('_', '-')})")
        return Path(value)

    def opt_path(self, key: str) -> Path | None:
        value = self.values.get(key)
        return Path(value) if value not in (None, "") else None

    def gpus(self, key: str) -> list[int]:
        return list(self.values.get(key) or [])

    @property
    def workers_per_gpu(self) -> int:
        return int(self.values.get("workers_per_gpu", 1))


def parse_gpu_list(text: str | list[int]) -> list[int]:
    if isinstance(text, list):
        items = text
    else:
        items = [item for item in str(text).replace(" ", "").split(",") if item != ""]
    try:
        gpus = [int(item) for item in items]
    except ValueError as error:
        raise ConfigError(f"GPU list must be comma-separated integers, got {text!r}") from error
    if any(gpu < 0 for gpu in gpus) or len(set(gpus)) != len(gpus):
        raise ConfigError(f"GPU list must hold distinct non-negative integers, got {text!r}")
    return gpus


def load_site(path: str | Path | None, overrides: dict[str, Any] | None = None) -> Site:
    """Site config from ``path`` (or <component>/site.local.toml when present), then CLI ``overrides``."""
    values: dict[str, Any] = {}
    source = "<none>"
    if path is None and (COMPONENT_ROOT / "site.local.toml").is_file():
        path = COMPONENT_ROOT / "site.local.toml"
    if path is not None:
        path = Path(path).resolve()
        values = load_toml(path)
        source = str(path)
        allowed = set(SITE_PATH_KEYS) | set(SITE_OPTIONAL_PATH_KEYS) | set(SITE_GPU_KEYS) | {"workers_per_gpu"}
        _unknown(values, allowed, source)
        for key in (*SITE_PATH_KEYS, *SITE_OPTIONAL_PATH_KEYS):
            if key in values:
                if not isinstance(values[key], str):
                    raise ConfigError(f"{source}: {key} must be a string path")
                candidate = Path(os.path.expanduser(values[key]))
                values[key] = str(candidate if candidate.is_absolute() else (path.parent / candidate))
    for key, value in (overrides or {}).items():
        if value is not None:
            values[key] = value
    for key in SITE_GPU_KEYS:
        if key in values:
            values[key] = parse_gpu_list(values[key])
    if "workers_per_gpu" in values:
        wpg = values["workers_per_gpu"]
        if isinstance(wpg, bool) or not isinstance(wpg, int) or wpg < 1:
            raise ConfigError(f"site config ({source}): workers_per_gpu must be an integer >= 1")
    return Site(values=values, source=source)


# ------------------------------------------------------------------------------------------------ bundle
@dataclass
class Configs:
    taskset: TaskSet
    arms: dict[str, Arm]
    models: dict[str, ModelConfig]
    assets: dict[str, Any]
    pricing: dict[str, dict[str, dict[str, float]]]
    config_dir: Path

    def arm(self, key: str) -> Arm:
        if key not in self.arms:
            raise ConfigError(f"unknown arm {key!r}; known: {', '.join(self.arms)}")
        return self.arms[key]


def load_all(config_dir: str | Path | None = None, taskset: str = "s15") -> Configs:
    config_dir = Path(config_dir) if config_dir else CONFIG_DIR
    if not re.match(r"^[A-Za-z0-9_-]+$", taskset):
        raise ConfigError(f"invalid task set name {taskset!r}")
    models, assets = load_models(config_dir / "models.toml")
    return Configs(
        taskset=load_taskset(config_dir / f"{taskset}.toml"),
        arms=load_arms(config_dir / "arms.toml", set(models)),
        models=models,
        assets=assets,
        pricing=load_pricing(config_dir / "pricing.toml"),
        config_dir=config_dir,
    )


def ensure_harness_importable() -> Path:
    """Make ``import policy_harness`` resolve to this component's package; returns the package directory.

    Refuses a ``policy_harness`` already imported from elsewhere (an environment may hold another package of that
    name).
    """
    import sys

    package = HARNESS_PACKAGE_DIR
    if not (package / "episode_queue.py").is_file():
        raise ConfigError(f"policy harness package not found at {package}")
    loaded = sys.modules.get("policy_harness")
    if loaded is not None:
        origin = Path(getattr(loaded, "__file__", "") or "").resolve()
        if origin.parent != package:
            raise ConfigError(f"policy_harness is already imported from {origin}, not from {package}")
    if not sys.path or sys.path[0] != str(COMPONENT_ROOT):
        sys.path.insert(0, str(COMPONENT_ROOT))
    return package
