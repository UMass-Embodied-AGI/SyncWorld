# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Command line of the RoboLab evaluation component (``run_eval.py <command>``)."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

from robolab_eval import calibration, config, hygiene, plan, procs, servers, summarize, workers
from robolab_eval.config import (
    COMPONENT_ROOT,
    REPO_ROOT,
    SITE_GPU_KEYS,
    SITE_OPTIONAL_PATH_KEYS,
    SITE_PATH_KEYS,
    ConfigError,
    Configs,
    Site,
    load_all,
    load_reference,
    load_site,
)


def log(message: str) -> None:
    try:
        print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)
    except OSError:  # the terminal or the pipe reader is gone (e.g. after a hangup): drop the output, keep cleaning up
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 1)
        os.close(devnull)


# ------------------------------------------------------------------------------------------------ parser
def _site_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("site (override keys of the site TOML)")
    group.add_argument("--site", type=Path, default=None,
                       help="Site TOML (default: <component>/site.local.toml if present).")
    group.add_argument("--config-dir", type=Path, default=None, help=argparse.SUPPRESS)
    for key in (*SITE_PATH_KEYS, *SITE_OPTIONAL_PATH_KEYS):
        group.add_argument(f"--{key.replace('_', '-')}", dest=f"site_{key}", default=None, metavar="PATH")
    for key in SITE_GPU_KEYS:
        group.add_argument(f"--{key.replace('_', '-')}", dest=f"site_{key}", default=None, metavar="0,1,...")
    group.add_argument("--workers-per-gpu", dest="site_workers_per_gpu", type=int, default=None)


def _select_args(parser: argparse.ArgumentParser, *, arms_required: bool) -> None:
    parser.add_argument("--arm", action="append", required=arms_required, default=None, metavar="KEY",
                        help="Arm key from configs/arms.toml (repeatable).")
    parser.add_argument("--taskset", default="s15", help="Task set config name (configs/<name>.toml).")
    parser.add_argument("--episodes", default=None, help="'1-10' (default: the task set's range), '172', '1,3,5', 'smoke'.")
    parser.add_argument("--tasks", default=None, help="Comma-separated task names (default: all of the task set).")
    parser.add_argument("--calibration-override", choices=["config", "clip", "null"], default="config",
                        help="Calibration mode of every task: as configured (default), all clip, or all null.")
    parser.add_argument("--allow-non-neutral-paths", action="store_true",
                        help="Accept a run directory whose path would reveal the condition to the policy.")


def _run_dir_arg(parser: argparse.ArgumentParser, required: bool = True) -> None:
    parser.add_argument("--run-dir", required=required, default=None,
                        help="Run directory; a bare name is placed under runs_root.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_eval.py", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check", help="Read-only checks of envs, RoboLab, harness, GPUs, assets, clips, CLIs.")
    _site_args(p)
    p.add_argument("--arm", action="append", default=None, help="Check the CLIs these arms need (repeatable).")
    p.add_argument("--taskset", default="s15")
    p.add_argument("--calibration-override", choices=["config", "clip", "null"], default="config")
    p.add_argument("--no-gpu", action="store_true", help="Skip nvidia-smi and the memory-fit rule.")
    p.add_argument("--hash", action="store_true", help="Also verify md5/sha256 of every asset file (slow).")
    p.add_argument("--fast-clips", action="store_true", help="Container frame counts instead of decoding.")
    p.add_argument("--skip-cli-version", action="store_true", help="Do not run `codex/claude --version`.")
    p.add_argument("--json", action="store_true", help="Print the checks as JSON.")

    p = sub.add_parser("plan", help="Write and print plan.json (argv per key, submission order).")
    _site_args(p)
    _select_args(p, arms_required=True)
    _run_dir_arg(p)

    p = sub.add_parser("calibrate", help="Validate clips; record the missing ones (Isaac Sim, one Kit per GPU).")
    _site_args(p)
    p.add_argument("--taskset", default="s15")
    p.add_argument("--tasks", default=None)
    p.add_argument("--calibration-override", choices=["config", "clip", "null"], default="config")
    p.add_argument("--gpus", default=None, help="Recorder GPUs (default: worker_gpus).")
    p.add_argument("--record-timeout-min", type=float, default=90.0)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--dry-run", action="store_true", help="Validate only; list what would be recorded.")
    _run_dir_arg(p, required=False)

    p = sub.add_parser("serve", help="Start the world-model servers of a run (one per server GPU).")
    _site_args(p)
    _run_dir_arg(p)
    p.add_argument("--model-config", default="syncworld-v2")
    p.add_argument("--gpus", default=None, help="Server GPUs (default: server_gpus).")
    p.add_argument("--foreground", action="store_true", help="Stay attached; Ctrl-C stops the servers.")
    p.add_argument("--server-timeout-s", type=float, default=1800.0)
    p.add_argument("--allow-non-neutral-paths", action="store_true")

    p = sub.add_parser("stop-servers", help="Stop the servers started by `serve` for a run.")
    _site_args(p)
    _run_dir_arg(p)

    p = sub.add_parser("run", help="calibrate -> plan -> servers -> submit -> workers -> wait -> summarize.")
    _site_args(p)
    _select_args(p, arms_required=True)
    _run_dir_arg(p)
    p.add_argument("--registry", type=Path, default=None, help="Use already-running servers of this registry.")
    p.add_argument("--skip-calibration", action="store_true", help="Only validate clips; never record.")
    p.add_argument("--continue-without-clip", action="store_true",
                   help="A task whose clip cannot be recorded runs with null calibration (flagged in the summary).")
    p.add_argument("--record-timeout-min", type=float, default=90.0)
    p.add_argument("--record-retries", type=int, default=2)
    p.add_argument("--episode-timeout-min", type=float, default=180.0)
    p.add_argument("--max-cost-usd", type=float, default=None)
    p.add_argument("--retry-failed", action="store_true", help="Give failed requests one more attempt.")
    p.add_argument("--keep-servers", action="store_true")
    p.add_argument("--force-layout", action="store_true", help="Skip the memory-fit rule.")
    p.add_argument("--stagger-s", type=float, default=20.0, help="Delay between worker starts.")
    p.add_argument("--max-requests", type=int, default=20, help="Worker recycles after this many requests.")
    p.add_argument("--server-timeout-s", type=float, default=1800.0)

    p = sub.add_parser("status", help="Queue counts, running requests, workers, servers, cost so far.")
    _site_args(p)
    _run_dir_arg(p)

    p = sub.add_parser("summarize", help="Write <run>/summary/.")
    _site_args(p)
    _run_dir_arg(p)
    p.add_argument("--taskset", default="s15")
    p.add_argument("--reference", type=Path, default=None,
                   help="Reference results TOML (default: configs/reference_results.toml; 'none' to omit).")

    p = sub.add_parser("compare", help="Paired comparison of the first --arm with each other --arm "
                                       "(MH-RD + Sato CI, exact stratified p, Holm).")
    _site_args(p)
    p.add_argument("--run-dir", action="append", required=True,
                   help="Run directory: one for every --arm, or one per --arm (in order).")
    p.add_argument("--arm", action="append", required=True, help="Arm label or key of each side (2+ values).")
    p.add_argument("--taskset", default="s15")

    p = sub.add_parser("archive", help="Tar a run without credentials, registries or robot assets.")
    _site_args(p)
    _run_dir_arg(p)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--include-videos", action="store_true")
    return parser


# ------------------------------------------------------------------------------------------------ helpers
def resolve_site(args: argparse.Namespace) -> Site:
    overrides = {key[len("site_"):]: value for key, value in vars(args).items() if key.startswith("site_")}
    return load_site(args.site, overrides)


def resolve_run_dir(value: str, site: Site) -> Path:
    path = Path(os.path.expanduser(value))
    if not path.is_absolute() and os.sep not in value and site.values.get("runs_root"):
        path = Path(site.values["runs_root"]) / value
    return path.resolve()


def selected_tasks(args: argparse.Namespace, configs: Configs) -> list[str]:
    if not getattr(args, "tasks", None):
        return [t.name for t in configs.taskset.tasks]
    names = [name.strip() for name in args.tasks.split(",") if name.strip()]
    for name in names:
        configs.taskset.task(name)
    return names


def gpu_arg(value: str | None, site: Site, key: str) -> list[int]:
    from robolab_eval.config import parse_gpu_list

    return parse_gpu_list(value) if value else site.gpus(key)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def update_run_json(run_dir: Path, **fields: Any) -> dict[str, Any]:
    path = run_dir / "run.json"
    data = summarize.read_json(path) or {}
    data.update(fields)
    write_json(path, data)
    return data


def platform_info(site: Site, *, gpus: bool = True) -> dict[str, Any]:
    from robolab_eval import envcheck

    info: dict[str, Any] = {"host": socket.gethostname(), "component_git_rev": envcheck.git_rev(REPO_ROOT),
                            "harness_dir": str(config.HARNESS_PACKAGE_DIR)}
    robolab = site.opt_path("robolab_dir")
    if robolab is not None and robolab.is_dir():
        info["robolab_commit"] = envcheck.git_rev(robolab)
    isaac = site.opt_path("isaac_python")
    if isaac is not None:
        info["isaac_env"] = envcheck.env_versions(str(isaac), ["isaacsim", "isaaclab", "torch", "numpy"])
    syncworld = site.opt_path("syncworld_python")
    if syncworld is not None:
        info["syncworld_env"] = envcheck.env_versions(str(syncworld), ["torch", "numpy"])
    if gpus:
        info["gpus"] = envcheck.gpu_list()
    info["ngx"] = envcheck.ngx_libraries()
    return info


def make_plan(args: argparse.Namespace, configs: Configs, site: Site, run_dir: Path,
              modes: dict[str, str], registry: Path | None = None) -> list[plan.Entry]:
    registry = (registry or run_dir / "registry").resolve()
    entries = plan.build_plan(
        configs, args.arm, run_dir=run_dir, calibration_root=site.path("calibration_root"),
        tasks=selected_tasks(args, configs), episodes=plan.parse_episodes(args.episodes, configs.taskset), modes=modes,
        registry=registry)
    reason = plan.validate_with_harness(entries)
    if reason:
        log(f"[plan] WARNING: {reason}")
    meta = {"taskset": configs.taskset.name, "run_dir": str(run_dir), "registry": str(registry),
            "calibration_root": str(site.path("calibration_root").resolve()),
            "arms": {key: configs.arm(key).label for key in dict.fromkeys(args.arm)}}
    return plan.merge_plan(run_dir, entries, meta)


def recorder_spec(site: Site, log_dir: Path, *, timeout_min: float, retries: int,
                  provenance: dict[str, Any]) -> calibration.RecorderSpec:
    from robolab_eval import envcheck

    extra = {"OMNI_CONFIG_PATH": str(site.opt_path("omni_config_path"))} if site.opt_path("omni_config_path") else {}
    gpus = {g["index"]: {"name": g["name"], "driver": g["driver"]} for g in (envcheck.gpu_list() or [])}
    return calibration.RecorderSpec(python=str(site.path("isaac_python")), script=config.SCRIPTS_DIR / "record_calibration.py",
                                    log_dir=log_dir, timeout_s=timeout_min * 60.0, retries=retries, extra_env=extra,
                                    provenance=provenance, gpu_info=gpus)


# ------------------------------------------------------------------------------------------------ commands
def cmd_check(args: argparse.Namespace) -> int:
    from robolab_eval import envcheck

    configs = load_all(args.config_dir, args.taskset)
    site = resolve_site(args)
    arm_keys = list(dict.fromkeys(args.arm or []))
    arms = [configs.arm(key) for key in arm_keys]
    model_names = sorted({a.model_config for a in arms if a.model_config} or set(configs.models))
    modes = plan.calibration_modes(configs, args.calibration_override)
    checks = [envcheck.Check("site config", "ok", site.source)]
    checks += envcheck.check_envs(site)
    checks.append(envcheck.check_harness())
    checks += envcheck.check_robolab(site, configs)
    if args.no_gpu:
        checks.append(envcheck.Check("GPUs", "skip", "--no-gpu"))
    else:
        checks += envcheck.check_gpus(site)
    checks.append(envcheck.check_ngx())
    checks += envcheck.check_assets(site, configs, model_names, do_hash=args.hash)
    checks += envcheck.check_clips(site, configs, modes, fast=args.fast_clips)
    backends = {a.backend for a in arms}
    if backends:
        checks += envcheck.check_clis(site, backends, run_versions=not args.skip_cli_version)
    else:
        checks.append(envcheck.Check("policy CLIs", "skip", "no --arm given"))
    runs_root = site.opt_path("runs_root")
    if runs_root is not None:
        issues = hygiene.problems(str(runs_root.resolve()))
        checks.append(envcheck.Check("runs_root neutrality", "fail" if issues else "ok", "; ".join(issues) or str(runs_root)))
    if args.json:
        print(json.dumps([c.__dict__ for c in checks], indent=1))
    else:
        print(envcheck.format_checks(checks))
    failed = [c.name for c in checks if c.status == "fail"]
    print(f"\n{len(checks)} checks: {sum(c.status == 'ok' for c in checks)} ok, "
          f"{sum(c.status == 'warn' for c in checks)} warn, {len(failed)} fail, {sum(c.status == 'skip' for c in checks)} skip")
    return 1 if failed else 0


def cmd_plan(args: argparse.Namespace) -> int:
    configs = load_all(args.config_dir, args.taskset)
    site = resolve_site(args)
    run_dir = resolve_run_dir(args.run_dir, site)
    for issue in hygiene.check_run_dir(run_dir, allow=args.allow_non_neutral_paths):
        log(f"[plan] WARNING (allowed): {issue}")
    entries = make_plan(args, configs, site, run_dir, plan.calibration_modes(configs, args.calibration_override))
    print(json.dumps({"plan": str(plan.plan_path(run_dir)), "keys": len(entries),
                      "arms": sorted({e.label for e in entries}),
                      "order": [e.key for e in entries[:5]] + (["..."] if len(entries) > 5 else [])}, indent=1))
    first = entries[0]
    print(f"first request argv ({first.key}):\n  " + " ".join(first.argv))
    return 0


def run_calibration(site: Site, configs: Configs, tasks: list[str], modes: dict[str, str], gpus: list[int], *,
                    log_dir: Path, timeout_min: float, retries: int, dry_run: bool, stop=None) -> dict[str, Any]:
    clip_tasks = [t for t in tasks if modes.get(t) == "clip"]  # never record a task configured "null"
    root = site.path("calibration_root")
    if not dry_run:
        root.mkdir(parents=True, exist_ok=True)
    prov = {"recorder": "scripts/record_calibration.py", **platform_info(site, gpus=False)}
    prov.pop("gpus", None)
    spec = recorder_spec(site, log_dir, timeout_min=timeout_min, retries=retries, provenance=prov) if not dry_run \
        else None
    return calibration.ensure_clips(root, clip_tasks, gpus, spec, stop=stop, dry_run=dry_run, log=log)


def cmd_calibrate(args: argparse.Namespace) -> int:
    configs = load_all(args.config_dir, args.taskset)
    site = resolve_site(args)
    modes = plan.calibration_modes(configs, args.calibration_override)
    tasks = selected_tasks(args, configs)
    run_dir = resolve_run_dir(args.run_dir, site) if args.run_dir else None
    log_dir = (run_dir / "logs" / "calibration") if run_dir else (site.path("calibration_root") / ".logs")
    stop = threading.Event()
    results = run_calibration(site, configs, tasks, modes, gpu_arg(args.gpus, site, "worker_gpus"), log_dir=log_dir,
                              timeout_min=args.record_timeout_min, retries=args.retries, dry_run=args.dry_run,
                              stop=stop)
    for task, result in results.items():
        print(f"{task:34s} {result['status']}" + (f"  {result.get('error')}" if result.get("error") else ""))
    if run_dir:
        write_json(run_dir / "logs" / "calibration" / "summary.json", results)
    bad = [t for t, r in results.items() if r["status"] not in ("valid", "existing", "recorded", "would-record")]
    return 1 if bad else 0


def start_servers(site: Site, configs: Configs, model_name: str, run_dir: Path, gpus: list[int], *,
                  timeout_s: float, stop=None) -> tuple[servers.ServerManager, dict[int, dict]]:
    if not gpus:
        raise ConfigError("no server GPUs (set server_gpus in the site config or pass --server-gpus)")
    if not servers.SERVER_SCRIPT.is_file():
        raise ConfigError(f"{servers.SERVER_SCRIPT} not found")
    model = configs.models[model_name]
    registry = run_dir / "registry"
    manager = servers.ServerManager(run_dir=run_dir, registry=registry, log_dir=run_dir / "logs" / "servers",
                                    model=model)
    for gpu in gpus:
        manager.commands[gpu] = servers.server_command(site, model, registry, gpu)
        manager.envs[gpu] = servers.server_env(gpu)
    manager.start(log=log)
    try:
        ready = manager.wait_ready(timeout_s, stop=stop, log=log)
    except BaseException:
        manager.stop(log=log)
        raise
    return manager, ready


def cmd_serve(args: argparse.Namespace) -> int:
    configs = load_all(args.config_dir)
    site = resolve_site(args)
    run_dir = resolve_run_dir(args.run_dir, site)
    hygiene.check_run_dir(run_dir, allow=args.allow_non_neutral_paths)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / servers.STATE_FILE).is_file():
        raise ConfigError(f"{run_dir / servers.STATE_FILE} exists: servers may be running (stop-servers first)")
    manager, ready = start_servers(site, configs, args.model_config, run_dir, gpu_arg(args.gpus, site, "server_gpus"),
                                   timeout_s=args.server_timeout_s)
    update_run_json(run_dir, servers={str(g): r for g, r in ready.items()})
    log(f"[servers] registry {run_dir / 'registry'} ready ({len(ready)} server(s))")
    if not args.foreground:
        log("[servers] detached; stop them with `run_eval.py stop-servers --run-dir ...`")
        return 0
    try:
        while all(manager.alive().values()):
            time.sleep(5)
        log("[servers] a server exited; stopping the others")
    except KeyboardInterrupt:
        log("[servers] interrupted")
    manager.stop(log=log)
    return 0


def cmd_stop_servers(args: argparse.Namespace) -> int:
    site = resolve_site(args)
    servers.stop_recorded(resolve_run_dir(args.run_dir, site), log=log)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    configs = load_all(args.config_dir)
    site = resolve_site(args)
    run_dir = resolve_run_dir(args.run_dir, site)
    data = plan.load_plan(run_dir)
    if data is None:
        raise ConfigError(f"{run_dir} has no plan.json")
    queue = workers.open_queue(run_dir / "queue")
    entries = plan.plan_entries(data)
    progress = workers.completion(queue, entries)
    print(f"run {run_dir}: {len(entries)} planned keys; {progress['counts']}; complete={progress['complete']}")
    if progress["stranded"]:
        print(f"stranded in queue staging/: {progress['stranded']}")
    now = time.time()
    for request in queue.list("running"):
        worker = request.get("worker") or {}
        print(f"  running {request.get('label')}  {(now - request.get('started', now)) / 60:.1f} min  "
              f"attempt {request.get('attempts')}  {worker.get('worker_id')}")
    for beat in queue.workers():
        print(f"  worker {beat.get('worker_id')}: {beat.get('state')} served {beat.get('served')} pid "
              f"{beat.get('pid')} on {beat.get('host')} (heartbeat {now - beat.get('updated', now):.0f} s ago)")
    state = summarize.read_json(run_dir / servers.STATE_FILE) or {}
    for gpu, rec in state.items():
        print(f"  server GPU {gpu}: pid {rec['pid']} {'alive' if procs.pid_alive(rec['pid']) else 'gone'}")
    print(f"estimated spend so far: ${summarize.spend_so_far(run_dir, configs.pricing):.2f}")
    return 0


def cmd_summarize(args: argparse.Namespace) -> int:
    configs = load_all(args.config_dir, args.taskset)
    site = resolve_site(args)
    run_dir = resolve_run_dir(args.run_dir, site)
    reference = None
    if str(args.reference) != "none":
        reference = load_reference(args.reference or (configs.config_dir / "reference_results.toml"))
    qindex = None
    if (run_dir / "queue").is_dir():
        qindex = workers.queue_index(workers.open_queue(run_dir / "queue"))
    summary = summarize.summarize_run(run_dir, configs, reference=reference, queue_index=qindex)
    for label, arm in summary["arms"].items():
        lo, hi = arm["wilson95"]
        print(f"{label}: {arm['successes']}/{arm['n']}" + (f" ({100 * arm['rate']:.1f}%, Wilson 95% "
              f"{100 * lo:.1f}..{100 * hi:.1f})" if arm["n"] else "") + f"; cost ${arm['cost_counted_usd']:.2f}")
    print(f"wrote {run_dir / 'summary'}")
    return 0


def _run_lock(run_dir: Path) -> Path:
    """One `run` per run directory at a time (O_EXCL; a lock whose pid died on this host is taken over)."""
    lock = run_dir / ".run.lock"
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            holder = summarize.read_json(lock) or {}
            if holder.get("host") == socket.gethostname() and not procs.pid_alive(int(holder.get("pid", 0) or 0)):
                lock.unlink(missing_ok=True)
                continue
            raise ConfigError(f"{run_dir} is in use by another run ({holder}); remove {lock} if that is wrong")
        with os.fdopen(fd, "w") as handle:
            json.dump({"pid": os.getpid(), "host": socket.gethostname(), "time": time.time()}, handle)
        return lock
    raise ConfigError(f"cannot lock {run_dir}")


def check_layout(site: Site, *, with_servers: bool) -> list[str]:
    from robolab_eval import envcheck

    gpus = envcheck.gpu_list()
    if gpus is None:
        return ["nvidia-smi unavailable: memory-fit rule not checked"]
    total = {g["index"]: g["memory_total_mib"] / 1024 for g in gpus}
    server_gpus = set(site.gpus("server_gpus")) if with_servers else set()
    problems = []
    for gpu in sorted(server_gpus | set(site.gpus("worker_gpus"))):
        if gpu not in total:
            problems.append(f"GPU {gpu} not present")
            continue
        workers_here = site.workers_per_gpu if gpu in site.gpus("worker_gpus") else 0
        ok, need = workers.memory_fit(total[gpu], servers=int(gpu in server_gpus), workers=workers_here)
        if not ok:
            problems.append(f"GPU {gpu}: need {need:.1f} GiB > {total[gpu]:.1f} GiB")
    return problems


def resolve_modes(args, configs, site, run_dir, tasks, any_wm, stop) -> tuple[dict[str, str], dict[str, str]]:
    """Calibration pre-pass: returns (effective modes, tasks that fell back to null with the reason)."""
    modes = plan.calibration_modes(configs, args.calibration_override)
    fallback: dict[str, str] = {}
    if not any_wm:
        return modes, fallback
    results = run_calibration(site, configs, tasks, modes, site.gpus("worker_gpus"),
                              log_dir=run_dir / "logs" / "calibration", timeout_min=args.record_timeout_min,
                              retries=args.record_retries, dry_run=args.skip_calibration, stop=stop)
    write_json(run_dir / "logs" / "calibration" / "summary.json", results)
    bad = {t: (r.get("error") or "; ".join(r.get("report", {}).get("errors", [])) or r["status"])
           for t, r in results.items() if r["status"] not in ("valid", "existing", "recorded")}
    if bad and not args.continue_without_clip:
        raise ConfigError(f"calibration clips not available for {sorted(bad)}: {bad} "
                          "(fix them, or pass --continue-without-clip to run those tasks with null calibration)")
    for task, reason in bad.items():
        modes[task] = "null"
        fallback[task] = reason
        log(f"[calibration] {task}: runs WITHOUT a clip (null calibration; flagged): {reason}")
    return modes, fallback


def cmd_run(args: argparse.Namespace) -> int:
    configs = load_all(args.config_dir, args.taskset)
    site = resolve_site(args)
    run_dir = resolve_run_dir(args.run_dir, site)
    for issue in hygiene.check_run_dir(run_dir, allow=args.allow_non_neutral_paths):
        log(f"[run] WARNING (allowed): {issue}")
    arms = [configs.arm(key) for key in dict.fromkeys(args.arm)]
    wm_models = sorted({a.model_config for a in arms if a.kind == "world_model"})
    if len(wm_models) > 1:
        raise ConfigError(f"one run serves one world-model config, got {wm_models}")
    if not site.gpus("worker_gpus"):
        raise ConfigError("no worker GPUs (worker_gpus in the site config or --worker-gpus)")
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = _run_lock(run_dir)
    stop = threading.Event()
    manager = None
    try:
        start_new = bool(wm_models) and args.registry is None
        if not args.force_layout:
            problems = check_layout(site, with_servers=start_new)
            if any("need" in p or "not present" in p for p in problems):
                raise ConfigError(f"GPU layout fails the memory-fit rule: {problems} (or pass --force-layout)")
            for problem in problems:
                log(f"[run] WARNING: {problem}")
        tasks = selected_tasks(args, configs)
        modes, fallback = resolve_modes(args, configs, site, run_dir, tasks, bool(wm_models), stop)
        registry = args.registry.resolve() if args.registry else run_dir / "registry"
        entries = make_plan(args, configs, site, run_dir, modes, registry=registry)
        update_run_json(run_dir, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), site=site.values, site_source=site.source,
                        arms={a.key: a.label for a in arms}, calibration_fallback=fallback,
                        platform=platform_info(site), argv=sys.argv[1:])
        queue = workers.open_queue(run_dir / "queue")
        todo = workers.unfinished(queue, entries, retry_failed=args.retry_failed)
        if not todo:
            log("[run] every planned key is finished (or failed; --retry-failed retries those); nothing to run")
            wm_models = []
        if wm_models:
            model = configs.models[wm_models[0]]
            if start_new:
                if (run_dir / servers.STATE_FILE).is_file():
                    raise ConfigError(f"{run_dir / servers.STATE_FILE} exists: servers of an earlier `serve` may be "
                                      "running; pass --registry <run>/registry or stop-servers first")
                manager, ready = start_servers(site, configs, wm_models[0], run_dir, site.gpus("server_gpus"),
                                               timeout_s=args.server_timeout_s, stop=stop)
            else:
                ready = {}
                for path in sorted(registry.glob("*.json")):
                    entry = json.loads(path.read_text())
                    ready[path.stem] = {"entry": {k: v for k, v in entry.items() if k != "token"},
                                        "info": servers.verify_server(model, entry)}
                if not ready:
                    raise ConfigError(f"no server entries in {registry}")
                log(f"[servers] using {len(ready)} running server(s) from {registry} (verified)")
            update_run_json(run_dir, servers={str(k): v for k, v in ready.items()})
        submitted = workers.submit_entries(queue, entries, retry_failed=args.retry_failed, log=log)
        log(f"[queue] submitted {len(submitted['submitted'])}, already queued {len(submitted['queued'])}, finished "
            f"{len(submitted['finished'])}, failed {len(submitted['failed'])}")
        slots = []
        index = 0
        for gpu in site.gpus("worker_gpus"):
            for i in range(site.workers_per_gpu):
                worker_id = f"{run_dir.name}-g{gpu}-w{i}"
                slots.append(workers.WorkerSlot(
                    worker_id=worker_id, gpu=gpu,
                    cmd=workers.worker_command(str(site.path("isaac_python")), config.SCRIPTS_DIR, run_dir / "queue", worker_id,
                                               max_requests=args.max_requests),
                    env=workers.worker_env(gpu, omni_config_path=site.values.get("omni_config_path"),
                                           codex_bin=site.values.get("codex_bin"),
                                           claude_bin=site.values.get("claude_bin")),
                    log_path=run_dir / "logs" / "workers" / f"{worker_id}.log", initial_delay_s=index * args.stagger_s))
                index += 1
        runner = workers.QueueRunner(
            queue=queue, entries=entries, slots=slots, episode_timeout_s=args.episode_timeout_min * 60.0,
            max_cost_usd=args.max_cost_usd, cost_fn=lambda: summarize.spend_so_far(run_dir, configs.pricing),
            servers_alive_fn=manager.alive if manager else None, status_path=run_dir / "status.json", log=log)
        outcome = runner.run(stop) if todo else {"reason": "nothing to run", "events": [], "slots": {},
                                                 "progress": workers.completion(queue, entries)}
        log(f"[run] queue loop ended: {outcome['reason']}; {outcome['progress']['counts']}")
        if outcome["progress"]["stranded"]:
            log(f"[run] WARNING: requests stranded in queue staging/: {outcome['progress']['stranded']}")
        update_run_json(run_dir, finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), outcome=outcome)
    except KeyboardInterrupt:
        stop.set()
        log("[run] interrupted")
        return 130
    finally:
        if manager is not None and not args.keep_servers:
            manager.stop(log=log)
        elif manager is not None:
            log(f"[servers] kept running (registry {run_dir / 'registry'}); stop with stop-servers")
        lock.unlink(missing_ok=True)
    reference = load_reference(configs.config_dir / "reference_results.toml")
    qindex = workers.queue_index(workers.open_queue(run_dir / "queue"))
    summary = summarize.summarize_run(run_dir, configs, reference=reference, queue_index=qindex)
    for label, arm in summary["arms"].items():
        log(f"[summary] {label}: {arm['successes']}/{arm['n']}; cost ${arm['cost_counted_usd']:.2f}")
    log(f"[run] summary in {run_dir / 'summary'}")
    return 0 if outcome["progress"]["complete"] else 1


def cmd_compare(args: argparse.Namespace) -> int:
    from robolab_eval import stats

    configs = load_all(args.config_dir, args.taskset)
    site = resolve_site(args)
    if len(args.arm) < 2 or len(args.run_dir) not in (1, len(args.arm)):
        raise ConfigError("give 2+ --arm values and either one --run-dir or one per --arm")
    run_dirs = [resolve_run_dir(r, site) for r in (args.run_dir * len(args.arm) if len(args.run_dir) == 1
                                                   else args.run_dir)]
    sides = []
    for run_dir, arm in zip(run_dirs, args.arm):
        label = configs.arms[arm].label if arm in configs.arms else arm
        keys = summarize.collect(run_dir, configs).get(label)
        if keys is None:
            raise ConfigError(f"arm {arm!r} (label {label}) is not in {run_dir}/plan.json")
        sides.append((f"{label}@{run_dir.name}", keys))
    rows = [(sides[0][0], name, summarize.compare_runs(sides[0][1], keys)) for name, keys in sides[1:]]
    adjusted = stats.holm([r[2]["p_two_sided"] for r in rows])
    for (a, b, res), p_holm in zip(rows, adjusted):
        print(f"{a} vs {b}: {res['a']}/{res['n']} vs {res['b']}/{res['n']} on {res['n']} paired keys, "
              f"{res['strata']} tasks | MH-RD {100 * res['mh_rd']:+.1f} pts (Sato 95% CI {100 * res['ci_lo']:+.1f}.."
              f"{100 * res['ci_hi']:+.1f}) | exact stratified two-sided p {res['p_two_sided']:.4f}"
              + (f", Holm {p_holm:.4f}" if len(rows) > 1 else ""))
    print("Pair only arms run on the same GPU type and policy backend.")
    return 0


ARCHIVE_EXCLUDED_DIRS = {"codex_home", "claude_workdir", "registry", "robot_assets", "__pycache__"}
ARCHIVE_EXCLUDED_FILES = {".run.lock"}


def archive_members(run_dir: Path, *, include_videos: bool) -> list[Path]:
    """Files to archive: never follows or stores symlinks; skips credentials, registries, robot assets."""
    members = []
    for root, dirs, files in os.walk(run_dir, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in ARCHIVE_EXCLUDED_DIRS and not os.path.islink(os.path.join(root, d)))
        for name in sorted(files):
            path = Path(root) / name
            if path.is_symlink() or name in ARCHIVE_EXCLUDED_FILES or name.endswith(".tmp"):
                continue
            if not include_videos and name.endswith(".mp4"):
                continue
            members.append(path)
    return members


def cmd_archive(args: argparse.Namespace) -> int:
    import tarfile

    site = resolve_site(args)
    run_dir = resolve_run_dir(args.run_dir, site)
    out = args.out.resolve()
    if run_dir in out.parents:
        raise ConfigError("write the archive outside the run directory")
    members = archive_members(run_dir, include_videos=args.include_videos)
    tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
    with tarfile.open(tmp, "w") as tar:
        for path in members:
            tar.add(path, arcname=str(Path(run_dir.name) / path.relative_to(run_dir)), recursive=False)
    os.replace(tmp, out)
    log(f"[archive] {len(members)} file(s) -> {out}")
    return 0


COMMANDS = {
    "check": cmd_check, "plan": cmd_plan, "calibrate": cmd_calibrate, "serve": cmd_serve,
    "stop-servers": cmd_stop_servers, "run": cmd_run, "status": cmd_status, "summarize": cmd_summarize,
    "compare": cmd_compare, "archive": cmd_archive,
}


def interrupt_on_signals() -> dict[int, Any]:
    """Make SIGTERM and SIGHUP (e.g. a closed SSH session) stop a command the way Ctrl-C does, so `run` still stops
    its workers and servers. Only the first of them interrupts; later ones cannot cut that cleanup short. A signal
    inherited as ignored (SIGHUP under nohup) stays ignored. Returns the previous handlers."""
    if threading.current_thread() is not threading.main_thread():
        return {}
    terminals = [fd for fd in (1, 2) if os.isatty(fd)]  # checked now: a hung-up terminal no longer reports as one
    caught: list[int] = []

    def handler(signum: int, frame: Any) -> None:
        if caught:
            return
        caught.append(signum)
        if signum == signal.SIGHUP and terminals:  # the terminal is gone and writing to it fails: discard the output
            devnull = os.open(os.devnull, os.O_WRONLY)
            for fd in terminals:
                os.dup2(devnull, fd)
            os.close(devnull)
        raise KeyboardInterrupt

    previous = {}
    for sig in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(sig) == signal.SIG_DFL:
            previous[sig] = signal.signal(sig, handler)
    return previous


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    previous = interrupt_on_signals()
    try:
        return COMMANDS[args.command](args)
    except (ConfigError, hygiene.NeutralityError, servers.ServerError, calibration.ValidatorUnavailable) as error:
        print(f"run_eval.py {args.command}: error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(f"run_eval.py {args.command}: interrupted", file=sys.stderr)
        return 130
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


__all__ = ["main", "build_parser", "COMPONENT_ROOT"]
