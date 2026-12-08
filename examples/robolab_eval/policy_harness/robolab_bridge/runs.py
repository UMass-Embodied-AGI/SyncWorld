# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The runs (sequential episodes) of one task in one ``run_harness`` call (``runner.py``).

Kept free of RoboLab and Isaac Sim imports: ``run_task`` receives RoboLab's functions from the runner, so unit tests
drive the loop with stand-ins for them and the environment.

- ``--stop-after-success`` ends the loop after the first successful run (up to ``--num-runs`` tries at the task's
  one starting layout).
- ``--neutral-trace-names`` names each run's agent episode, and so its trace directory, ``<task>_<8 hex digits>``
  instead of ``<task>_run<idx>``: the policy is shown the paths of its images, which would otherwise say which run of
  the request it is in. The preview videos under ``world_model_previews/run<idx>`` are never shown to the policy.
"""

from __future__ import annotations

import secrets
from collections.abc import Callable
from pathlib import Path
from typing import Any

from policy_harness.world_model import WorldModelImaginer


def neutral_trace_name(task_env: str, trace_root: Path) -> str:
    """``<task>_<8 hex digits>``, not yet used under ``trace_root``: a run's trace name without its index."""
    while True:
        name = f"{task_env}_{secrets.token_hex(4)}"
        if not (trace_root / name).exists():
            return name


def run_task(
    *,
    task_env: str,
    num_runs: int,
    env: Any,
    client: Any,
    imaginer: Any,
    scene_output_dir: Path,
    episode_results: Any,
    get_run_data: Callable[..., dict[str, Any] | None],
    play: Callable[[int], tuple[Any, Any, Any]],
    summarize: Callable[..., Any],
    extra_fields: Callable[[], dict[str, Any]],
    stop_after_success: bool = False,
    neutral_trace_names: bool = False,
    log: Callable[[str], None] = print,
) -> Any:
    """Run the ``num_runs`` runs of ``task_env`` in ``env`` and return the updated ``episode_results``.

    ``get_run_data`` is RoboLab's (the recorded result of a run done earlier, else ``None``); ``play(run_idx)`` runs
    one episode with ``client`` (RoboLab's ``run_episode``) and returns its ``(env_results, msgs, timing)``;
    ``summarize(run_idx=, env_results=, msgs=, timing=, extra_fields=, episode_results=)`` records it (RoboLab's
    ``summarize_run``) and returns the updated results; ``extra_fields()`` gives the harness fields of a finished
    run. A run's outcome is ``env.get_env_results()[0]["success"]``, read before ``env.reset_eval_state()``.
    """
    for run_idx in range(num_runs):
        done = get_run_data(episode_results=episode_results, env_name=task_env, episode=run_idx)
        if done is not None:
            log(f"[policy_harness] {task_env} run {run_idx} already done; skipping.")
            if stop_after_success and done.get("success"):
                log(f"[policy_harness] {task_env} run {run_idx} succeeded; --stop-after-success ends the task.")
                break
            continue
        if isinstance(imaginer, WorldModelImaginer):  # candidate keys restart every episode
            imaginer.save_dir = scene_output_dir / "world_model_previews" / f"run{run_idx}"
        trace_name = neutral_trace_name(task_env, scene_output_dir / "harness") if neutral_trace_names else None
        client.trace_name = trace_name
        env_results, msgs, timing = play(run_idx)
        success = bool(env.get_env_results()[0]["success"])
        fields = extra_fields()
        if trace_name is not None:
            fields["harness_trace_name"] = trace_name
        episode_results = summarize(
            run_idx=run_idx,
            env_results=env_results,
            msgs=msgs,
            timing=timing,
            extra_fields=fields,
            episode_results=episode_results,
        )
        env.reset_eval_state()
        if stop_after_success and success:
            log(f"[policy_harness] {task_env} run {run_idx} succeeded; --stop-after-success ends the task.")
            break
    return episode_results
