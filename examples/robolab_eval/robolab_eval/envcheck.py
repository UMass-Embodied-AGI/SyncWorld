# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Read-only environment checks (``run_eval.py check``): envs, RoboLab, harness, GPUs, NGX, assets, clips, CLIs.

Nothing here starts Isaac Sim, a server or a policy CLI; large files are only hashed with ``--hash``.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from robolab_eval.config import ConfigError, Configs, Site

ROBOLAB_COMMIT = "ad45d4f974725d020f82c2b0d77d78533aeba2b3"  # the RoboLab revision of the reference runs
# Isaac env versions of the reference runs, installed by setup/install_isaac_env.sh (keep the two in sync).
ISAAC_PINS = {"isaacsim": "5.1.0", "isaaclab": "2.3.2.post1", "torch": "2.7.0+cu128"}
FRANKA_USD = "assets/robots/franka_robotiq_2f_85_flattened.usd"
FRANKA_SHA16 = "f555695465687548"
LFS_POINTER = b"version https://git-lfs.github.com/spec/"
NGX_GLOBS = ("/usr/lib/x86_64-linux-gnu/libnvidia-ngx.so*", "/usr/lib/aarch64-linux-gnu/libnvidia-ngx.so*",
             "/usr/lib64/libnvidia-ngx.so*", "/usr/lib/libnvidia-ngx.so*")
_VERSIONS_SNIPPET = (
    "import json, sys, importlib.metadata as m\n"
    "out = {'python': sys.version.split()[0], 'executable': sys.executable}\n"
    "for name in sys.argv[1:]:\n"
    "    try:\n"
    "        out[name] = m.version(name)\n"
    "    except m.PackageNotFoundError:\n"
    "        out[name] = None\n"
    "print(json.dumps(out))\n"
)


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail | skip
    detail: str = ""


def _run(cmd: list[str], timeout: float = 60.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as error:
        return 127, str(error)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def env_versions(python: str, packages: list[str]) -> dict[str, Any] | None:
    code, out = _run([python, "-I", "-B", "-c", _VERSIONS_SNIPPET, *packages], timeout=120.0)
    if code != 0:
        return None
    try:
        return json.loads(out.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return None


def file_digest(path: Path, algo: str) -> str:
    digest = hashlib.new(algo)
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def gpu_list() -> list[dict[str, Any]] | None:
    """[{index, name, memory_total_mib, driver}] from nvidia-smi, or None when unavailable."""
    code, out = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                      "--format=csv,noheader,nounits"], timeout=30.0)
    if code != 0:
        return None
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4 and parts[0].isdigit():
            gpus.append({"index": int(parts[0]), "name": parts[1], "memory_total_mib": float(parts[2]),
                         "driver": parts[3]})
    return gpus


def ngx_libraries() -> list[str]:
    found = sorted({p for pattern in NGX_GLOBS for p in glob.glob(pattern)})
    if not found:
        code, out = _run(["ldconfig", "-p"], timeout=20.0)
        if code == 0:
            found = sorted({line.split("=>")[-1].strip() for line in out.splitlines() if "libnvidia-ngx.so" in line})
    return found


def git_rev(path: Path) -> str:
    code, out = _run(["git", "--no-optional-locks", "-C", str(path), "rev-parse", "HEAD"], timeout=20.0)
    return out.strip() if code == 0 and re.fullmatch(r"[0-9a-f]{40}", out.strip()) else "unknown"


# ------------------------------------------------------------------------------------------------ checks
def check_envs(site: Site) -> list[Check]:
    checks = []
    specs = (("isaac_python", ["isaacsim", "isaaclab", "torch", "numpy", "scipy", "imageio", "imageio-ffmpeg",
                               "opencv-python", "robolab"], "3.11"),
             ("syncworld_python", ["torch", "numpy", "scipy", "av", "imageio"], "3.1"))
    for key, packages, prefix in specs:
        try:
            python = str(site.path(key))
        except ConfigError as error:
            checks.append(Check(f"env {key}", "fail", str(error)))
            continue
        info = env_versions(python, packages)
        if info is None:
            checks.append(Check(f"env {key}", "fail", f"{python} does not run"))
            continue
        missing = [p for p in packages if info.get(p) is None and p not in ("opencv-python", "robolab", "av")]
        status = "fail" if missing or not info["python"].startswith(prefix) else "ok"
        detail = ", ".join(f"{k} {v}" for k, v in info.items() if k != "executable")
        if missing:
            detail += f"; missing {missing}"
        off = [f"{name} {info.get(name)} (expected {want})" for name, want in ISAAC_PINS.items()
               if key == "isaac_python" and info.get(name) is not None and not _version_matches(info[name], want)]
        if off:
            status = "warn" if status == "ok" else status
            detail += f"; not the evaluated stack: {', '.join(off)} (results may differ from the reference runs)"
        checks.append(Check(f"env {key}", status, detail))
    return checks


def _version_matches(installed: str, pinned: str) -> bool:
    """``installed`` is ``pinned`` or a build of it: isaacsim reports 5.1.0 as 5.1.0.0, torch may add a local tag."""
    return installed == pinned or installed.startswith(pinned + ".") or installed.startswith(pinned + "+")


def check_robolab(site: Site, configs: Configs) -> list[Check]:
    try:
        root = site.path("robolab_dir")
    except ConfigError as error:
        return [Check("RoboLab", "fail", str(error))]
    if not root.is_dir():
        return [Check("RoboLab", "fail", f"{root} not found")]
    rev = git_rev(root)
    if rev == ROBOLAB_COMMIT:
        checks = [Check("RoboLab commit", "ok", rev)]
    elif rev == "unknown":
        checks = [Check("RoboLab commit", "warn", f"not a git checkout; expected {ROBOLAB_COMMIT}")]
    else:
        checks = [Check("RoboLab commit", "fail", f"{rev}, expected {ROBOLAB_COMMIT} (`git checkout {ROBOLAB_COMMIT[:7]}`)")]
    usd = root / FRANKA_USD
    if not usd.is_file():
        checks.append(Check("RoboLab LFS robot USD", "fail", f"{usd} missing"))
    else:
        sha16 = file_digest(usd, "sha256")[:16]
        checks.append(Check("RoboLab LFS robot USD", "ok" if sha16 == FRANKA_SHA16 else "fail",
                            f"sha256[:16] {sha16} (expected {FRANKA_SHA16})"))
    pointers = []
    for path in list(root.glob("assets/**/*.usd")) + list(root.glob("assets/**/*.usda")):
        try:
            if path.stat().st_size < 400 and path.read_bytes()[:60].startswith(LFS_POINTER):
                pointers.append(str(path.relative_to(root)))
        except OSError:
            continue
    checks.append(Check("RoboLab LFS pointers", "fail" if pointers else "ok",
                        f"{len(pointers)} unfetched LFS pointer file(s) {pointers[:5]}" if pointers else "none"))
    sources = list((root / "robolab" / "tasks").rglob("*.py")) if (root / "robolab" / "tasks").is_dir() else []
    texts = {}
    for path in sources:
        try:
            texts[path] = path.read_text(errors="ignore")
        except OSError:
            continue
    mismatched, unknown = [], []
    for task in configs.taskset.tasks:
        hit = next((t for t in texts.values() if re.search(rf"class\s+{task.name}\b", t)), None)
        match = re.search(r"episode_length_s\s*(?::\s*\w+\s*)?=\s*([0-9.]+)", hit or "")
        if match is None:
            unknown.append(task.name)
        elif round(float(match.group(1)) * 15) != task.steps:
            mismatched.append(f"{task.name}: RoboLab {float(match.group(1)) * 15:g} vs config {task.steps}")
    status = "warn" if mismatched or unknown else "ok"
    detail = "; ".join(mismatched) or "all step budgets match"
    if unknown:
        detail += f"; not found in RoboLab sources: {unknown}"
    checks.append(Check("task step budgets", status, detail))
    return checks


def check_harness() -> Check:
    from robolab_eval import config

    try:
        package = config.ensure_harness_importable()
        from policy_harness.episode_queue import EpisodeQueue  # noqa: F401
        from policy_harness.robolab_bridge.options import check_harness_args, harness_parser  # noqa: F401
    except Exception as error:
        return Check("policy harness", "fail", f"{type(error).__name__}: {error}")
    scripts = [name for name in ("serve_robolab.py", "record_calibration.py") if not (config.SCRIPTS_DIR / name).is_file()]
    return Check("policy harness", "fail" if scripts else "ok",
                 f"{package}" + (f"; missing {scripts} in {config.SCRIPTS_DIR}" if scripts else ""))


def check_gpus(site: Site, *, servers_on_workers: bool = True) -> list[Check]:
    gpus = gpu_list()
    if gpus is None:
        return [Check("GPUs", "fail", "nvidia-smi unavailable")]
    checks = [Check("GPUs", "ok", "; ".join(f"{g['index']}: {g['name']} {g['memory_total_mib'] / 1024:.0f} GiB driver "
                                            f"{g['driver']}" for g in gpus))]
    from robolab_eval.workers import memory_fit

    by_index = {g["index"]: g for g in gpus}
    server_gpus, worker_gpus = set(site.gpus("server_gpus")), set(site.gpus("worker_gpus"))
    for index in sorted(server_gpus | worker_gpus):
        if index not in by_index:
            checks.append(Check(f"GPU {index} layout", "fail", "not present"))
            continue
        ok, need = memory_fit(by_index[index]["memory_total_mib"] / 1024, servers=int(index in server_gpus),
                              workers=site.workers_per_gpu if index in worker_gpus else 0)
        checks.append(Check(f"GPU {index} memory fit", "ok" if ok else "fail",
                            f"need {need:.1f} GiB of {by_index[index]['memory_total_mib'] / 1024:.1f} GiB"))
    return checks


def check_ngx() -> Check:
    libs = ngx_libraries()
    return Check("NGX (DLSS) library", "ok" if libs else "warn",
                 ", ".join(libs) if libs else "libnvidia-ngx.so not found: Kit falls back to another denoiser and "
                 "frames differ from the reference")


def _check_files(name: str, root: Path, files: list[dict[str, Any]], *, do_hash: bool) -> Check:
    if not root.exists():
        return Check(name, "fail", f"{root} not found")
    problems, hashed = [], 0
    for entry in files:
        path = root / entry["path"]
        if not path.is_file():
            problems.append(f"{entry['path']} missing")
            continue
        if entry.get("size", "") != "" and path.stat().st_size != entry["size"]:
            problems.append(f"{entry['path']} size {path.stat().st_size} != {entry['size']}")
            continue
        if do_hash:
            for algo in ("md5", "sha256"):
                want = entry.get(algo)
                if want:
                    hashed += 1
                    if file_digest(path, algo) != want:
                        problems.append(f"{entry['path']} {algo} mismatch")
    detail = f"{root}: {len(files)} file(s), sizes {'ok' if not problems else 'checked'}"
    detail += f", {hashed} digest(s) verified" if do_hash else " (pass --hash to verify digests)"
    return Check(name, "fail" if problems else "ok", detail + ("; " + "; ".join(problems[:6]) if problems else ""))


def check_assets(site: Site, configs: Configs, model_names: list[str], *, do_hash: bool = False) -> list[Check]:
    checks = []
    assets = configs.assets
    for name in model_names:
        model = configs.models[name]
        try:
            ckpt = site.path("checkpoints_dir") / model.checkpoint_dirname
        except ConfigError as error:
            checks.append(Check(f"checkpoint {name}", "fail", str(error)))
            continue
        checks.append(_check_files(f"checkpoint {name}", ckpt, list(model.checkpoint_files), do_hash=do_hash))
    try:
        checks.append(_check_files("Cosmos3-Nano processor files", site.path("qwen_assets_dir"),
                                   assets["qwen"]["files"], do_hash=do_hash))
    except ConfigError as error:
        checks.append(Check("Cosmos3-Nano processor files", "fail", str(error)))
    base_config = site.opt_path("base_config_dir")
    if base_config is not None:  # raw training DCP checkpoints only
        ok = (base_config / "model" / "config.json").is_file()
        checks.append(Check("base config (raw DCP)", "ok" if ok else "fail",
                            f"{base_config}" + ("" if ok else ": model/config.json missing")))
    try:
        vae = site.path("vae_path")
        checks.append(_check_files("Wan2.2 VAE", vae.parent, [{"path": vae.name, "size": assets["vae"]["size"],
                                                               "sha256": assets["vae"]["sha256"]}], do_hash=do_hash))
    except ConfigError as error:
        checks.append(Check("Wan2.2 VAE", "fail", str(error)))
    return checks


def check_clips(site: Site, configs: Configs, modes: dict[str, str], *, fast: bool = False) -> list[Check]:
    from robolab_eval import calibration

    try:
        root = site.path("calibration_root")
    except ConfigError as error:
        return [Check("calibration clips", "fail", str(error))]
    tasks = [t.name for t in configs.taskset.tasks if modes.get(t.name) == "clip"]
    checks = []
    try:
        reports = calibration.check_clips(root, tasks, fast=fast)
    except calibration.ValidatorUnavailable as error:
        return [Check("calibration clips", "fail", f"cannot validate here: {error}")]
    for task, report in reports.items():
        status = "ok" if report.ok else ("warn" if not (root / task).exists() else "fail")
        detail = (f"{report.frames} frames" if report.ok else "; ".join(report.errors))
        if not (root / task).exists():
            detail = "missing: `run_eval.py calibrate` (or `run`) records it"
        extra = report.warnings + report.skipped
        checks.append(Check(f"clip {task}", status, detail + (f" ({'; '.join(extra)})" if extra else "")))
    nulls = [t.name for t in configs.taskset.tasks if modes.get(t.name) == "null"]
    if nulls:
        checks.append(Check("null-calibration tasks", "ok", f"{nulls} run without a clip (reference setting)"))
    return checks


def check_clis(site: Site, backends: set[str], *, run_versions: bool = True) -> list[Check]:
    checks = []
    for backend, key, env_name in (("codex", "codex_bin", "POLICY_HARNESS_CODEX_BIN"),
                                   ("claude", "claude_bin", "POLICY_HARNESS_CLAUDE_BIN")):
        if backend not in backends:
            continue
        binary = str(site.opt_path(key) or os.environ.get(env_name) or backend)
        if run_versions:
            code, out = _run([binary, "--version"], timeout=60.0)
            checks.append(Check(f"{backend} CLI", "ok" if code == 0 else "fail",
                                out.strip().splitlines()[0] if out.strip() else f"exit {code}"))
            if backend == "codex" and code == 0:
                checks.append(check_codex_features(binary))
        else:
            checks.append(Check(f"{backend} CLI", "skip", f"{binary} --version not run (--skip-cli-version)"))
    if "codex" in backends:
        from robolab_eval.config import ensure_harness_importable

        try:
            ensure_harness_importable()
            from policy_harness.llm import default_codex_auth  # the harness's own lookup (standard library only)
        except Exception as error:
            checks.append(Check("codex credentials", "fail", f"harness unavailable: {type(error).__name__}: {error}"))
            return checks
        auth = default_codex_auth()
        if auth is None:
            checks.append(Check("codex credentials", "skip", "POLICY_HARNESS_CODEX_AUTH=none"))
        elif auth.is_file():
            checks.append(Check("codex credentials", "ok", f"{auth} present (not read)"))
        else:
            checks.append(Check("codex credentials", "fail", f"{auth} missing: run `codex login` (file credential "
                                "store) or point POLICY_HARNESS_CODEX_AUTH at the credential file"))
    return checks


def check_codex_features(binary: str) -> Check:
    """Every feature the harness disables must exist in this Codex CLI: an unknown ``--disable`` aborts each call."""
    from robolab_eval.config import ensure_harness_importable

    try:
        ensure_harness_importable()
        from policy_harness.llm import LEAN_DISABLED_FEATURES
    except Exception as error:
        return Check("codex features", "fail", f"harness unavailable: {type(error).__name__}: {error}")
    code, out = _run([binary, "features", "list"], timeout=60.0)
    if code != 0:
        return Check("codex features", "fail", f"`{binary} features list` exited {code}")
    known = {line.split()[0] for line in out.splitlines() if line.strip()}
    missing = [feature for feature in LEAN_DISABLED_FEATURES if feature not in known]
    if missing:
        return Check("codex features", "fail", f"this Codex CLI lacks {missing}, which the harness disables: install "
                     "@openai/codex@0.174.0 (README, Setup)")
    return Check("codex features", "ok", f"knows the {len(LEAN_DISABLED_FEATURES)} features the harness disables")


def format_checks(checks: list[Check]) -> str:
    width = max((len(c.name) for c in checks), default=10)
    return "\n".join(f"[{c.status.upper():4}] {c.name.ljust(width)}  {c.detail}" for c in checks)
