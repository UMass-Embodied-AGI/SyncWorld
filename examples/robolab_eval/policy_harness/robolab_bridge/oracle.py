# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Ground-truth imagination: roll a plan out in the RoboLab simulator itself, then restore the state.

The rollout reproduces the physics part of ``ManagerBasedRLEnv.step`` (action processing, decimated
physics, rendering and sensor updates) and skips everything that belongs to the episode: the step
counters, terminations, rewards, recorders, commands, events and observation history. Restoring uses
``InteractiveScene.reset_to`` directly rather than ``env.reset_to``, because the latter calls
``_reset_idx``, which in ``RobolabEnv`` freezes the environment and exports its recording once the
episode has started.

``InteractiveScene.reset_to`` also sets every joint's position target to its position and its velocity
target to its velocity. Position-controlled action terms never write velocity targets, so a restored
velocity target would persist and change the arm's damping for the rest of the episode; the oracle
therefore snapshots and restores all joint targets.

PhysX solver caches are not part of the scene state, so re-simulating a plan after restoring diverges
slightly from its imagination under contact, and near-unstable contacts (a grasp on a rim) can turn that
into a different outcome. The oracle stands in for a perfect world model, so by default the real execution
of an imagined plan follows its imagination: ``follow`` selects the imagined trajectory of the committed
candidate and ``force`` sets the imagined state before each real step, leaving only one step of physics to
diverge. ``replay_error`` compares the state reached by the real execution with the imagined end state of
the executed candidate. Imaginations are stored under their candidate key (decision and candidate ID), not
under their actions: the same actions imagined twice can reach different outcomes, and the execution must
follow the candidate that was approved. The action hash only checks that the executed actions are that
candidate's. Contact-sensor histories keep imagined samples until the next real step overwrites them.

Runs on Isaac Lab 2.3 (Isaac Sim 5.1). Where newer Isaac Lab versions renamed an API or let the physics backend
perform the whole decimation in one ``sim.step``, the oracle follows whichever path the installed version takes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from policy_harness.imagination import Imagination
from policy_harness.robolab_bridge.lab import as_torch


def _clone_tree(tree: dict[str, Any]) -> dict[str, Any]:
    return {
        key: _clone_tree(value) if isinstance(value, dict) else as_torch(value).clone() for key, value in tree.items()
    }


def _is_rendering(env: Any) -> bool:
    if hasattr(env.sim, "is_rendering"):  # Lab 3
        value = env.sim.is_rendering
        return bool(value() if callable(value) else value)
    return env.sim.has_gui() or env.sim.has_rtx_sensors()


def _render_kwargs(env: Any) -> dict[str, Any]:
    # Lab 3 skips the Kit app loop when per-step rendering is disabled.
    return {"skip_app_pumping": not env.render_enabled} if hasattr(env, "render_enabled") else {}


def _rerenders_on_reset(env: Any) -> int:
    # Lab 2.3+ folds the deprecated ``rerender_on_reset`` flag into this count.
    count = getattr(env.cfg, "num_rerenders_on_reset", None)
    if count is None:
        count = int(bool(env.cfg.rerender_on_reset))
    rtx = getattr(env, "has_rtx_sensors", None)  # Lab 3; Lab 2 only has the simulation context's method
    rtx = env.sim.has_rtx_sensors() if rtx is None else (rtx() if callable(rtx) else rtx)
    return count if rtx else 0


def _set_joint_targets(articulation: Any, position: Any, velocity: Any, effort: Any) -> None:
    if hasattr(articulation, "set_joint_position_target_index"):  # Lab 3; the old names are deprecated
        articulation.set_joint_position_target_index(target=position)
        articulation.set_joint_velocity_target_index(target=velocity)
        articulation.set_joint_effort_target_index(target=effort)
    else:
        articulation.set_joint_position_target(position)
        articulation.set_joint_velocity_target(velocity)
        articulation.set_joint_effort_target(effort)


def _flatten(tree: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat = {}
    for key, value in tree.items():
        path = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten(value, path))
        else:
            flat[path] = value
    return flat


def state_max_abs_error(reference: dict[str, Any], current: dict[str, Any], *, suffixes: Sequence[str] = ()) -> float:
    """Largest absolute difference over matching leaves (optionally only paths ending in ``suffixes``)."""
    flat_reference = _flatten(reference)
    flat_current = _flatten(current)
    error = 0.0
    for path, value in flat_reference.items():
        if suffixes and not path.endswith(tuple(suffixes)):
            continue
        other = flat_current.get(path)
        if other is None:
            continue
        error = max(error, float((value - other).abs().max().item()) if value.numel() else 0.0)
    return error


def _action_key(actions: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(actions, dtype=np.float32).tobytes()).hexdigest()


@dataclass
class _Snapshot:
    scene_state: dict[str, Any]
    action: Any
    prev_action: Any
    joint_targets: dict[str, tuple[Any, Any, Any]]


@dataclass
class _Imagined:
    action_hash: str
    end_state: dict[str, Any]
    path: list[_Snapshot] | None
    actions: np.ndarray | None = None  # the imagined actions, to check an executed prefix

    def prefix_key(self, steps: int) -> str:
        if self.actions is None:
            raise ValueError("no imagined actions stored to check a prefix against")
        return _action_key(self.actions[:steps])


class RoboLabOracle:
    """Imaginer backed by the live simulator; requires a single-environment ``RobolabEnv``."""

    source = "robolab_oracle"

    def __init__(self, env: Any, cameras: Sequence[str], *, follow_imagination: bool = True) -> None:
        if env.num_envs != 1:
            raise ValueError(f"the oracle supports one environment, got {env.num_envs}")
        self.env = env
        self.cameras = list(cameras)
        self.follow_imagination = follow_imagination
        self._imagined: dict[str, _Imagined] = {}
        self._following: list[_Snapshot] | None = None

    def imagine(self, actions: np.ndarray, *, context_frames: dict[str, np.ndarray], candidate_key: str) -> Imagination:
        del context_frames  # the simulator holds the true current state
        if candidate_key in self._imagined:
            raise ValueError(f"candidate {candidate_key} was already imagined")
        snapshot = self._snapshot()
        frames: dict[str, list[np.ndarray]] = {camera: [] for camera in self.cameras}
        path: list[_Snapshot] | None = [] if self.follow_imagination else None
        try:
            self._rollout(actions, frames, path)
            end_state = _clone_tree(self.env.scene.get_state(is_relative=False))
        finally:
            self._restore(snapshot)
        self._imagined[candidate_key] = _Imagined(
            _action_key(actions), end_state, path, np.array(actions, dtype=np.float32, copy=True)
        )
        current = self.env.scene.get_state(is_relative=False)
        diagnostics = {"restore_max_abs_error": state_max_abs_error(snapshot.scene_state, current)}
        return Imagination(frames, self.source, diagnostics)

    def replay_error(
        self, candidate_key: str | None, executed_actions: np.ndarray, prefix_steps: int | None = None
    ) -> dict[str, float] | None:
        """Compare the current state with the imagined end state of the executed candidate, if one was executed.

        Call once the actions have been executed for real. Clears stored imaginations. A candidate executed only up to
        ``prefix_steps`` has no imagined end state to compare with (None).
        """
        imagined = self._lookup(candidate_key, executed_actions, prefix_steps)
        self._imagined.clear()
        if imagined is None or prefix_steps is not None:
            return None
        end_state = imagined.end_state
        current = self.env.scene.get_state(is_relative=False)
        return {
            "root_pose_max_abs_error": state_max_abs_error(end_state, current, suffixes=("root_pose",)),
            "joint_position_max_abs_error": state_max_abs_error(end_state, current, suffixes=("joint_position",)),
        }

    def follow(self, candidate_key: str | None, actions: np.ndarray, prefix_steps: int | None = None) -> bool:
        """Make the coming real execution of ``actions`` follow the imagination of candidate ``candidate_key``.

        With ``prefix_steps`` only the candidate's first steps were committed: those follow the imagination, and any
        later rows of ``actions`` run freely. False when no imagined candidate is executed (``candidate_key`` is None)
        or following is off.
        """
        imagined = self._lookup(candidate_key, actions, prefix_steps)
        if imagined is None or not self.follow_imagination or imagined.path is None:
            self._following = None
        else:
            self._following = imagined.path if prefix_steps is None else imagined.path[:prefix_steps]
        return self._following is not None

    def force(self, index: int) -> None:
        """Before real action ``index`` (0-based) of the followed plan, set the state imagined after ``index`` actions.

        Action 0 starts from the state the imagination started from, so only later actions need it.
        """
        if self._following is not None and 1 <= index <= len(self._following):
            self._restore(self._following[index - 1], rerender=False)

    def clear(self) -> None:
        """Forget stored imaginations, e.g. at the start of an episode."""
        self._imagined.clear()
        self._following = None

    # ------------------------------------------------------------------ internals

    def _lookup(
        self, candidate_key: str | None, actions: np.ndarray, prefix_steps: int | None = None
    ) -> _Imagined | None:
        if candidate_key is None:
            return None
        imagined = self._imagined.get(candidate_key)
        if imagined is None:
            raise KeyError(f"candidate {candidate_key} was not imagined")
        if prefix_steps is None:
            same = imagined.action_hash == _action_key(actions)
        else:
            same = imagined.prefix_key(prefix_steps) == _action_key(np.asarray(actions)[:prefix_steps])
        if not same:
            raise ValueError(f"the executed actions differ from the imagined actions of candidate {candidate_key}")
        return imagined

    def _snapshot(self) -> _Snapshot:
        manager = self.env.action_manager
        return _Snapshot(
            scene_state=_clone_tree(self.env.scene.get_state(is_relative=False)),
            action=manager.action.clone(),
            prev_action=manager.prev_action.clone(),
            joint_targets={
                name: (
                    as_torch(articulation.data.joint_pos_target).clone(),
                    as_torch(articulation.data.joint_vel_target).clone(),
                    as_torch(articulation.data.joint_effort_target).clone(),
                )
                for name, articulation in self.env.scene.articulations.items()
            },
        )

    def _rollout(
        self, actions: np.ndarray, frames: dict[str, list[np.ndarray]], path: list[_Snapshot] | None = None
    ) -> None:
        import torch

        env = self.env
        is_rendering = _is_rendering(env)
        render_kwargs = _render_kwargs(env)
        # One sim.step per env step when the physics backend performs the decimation itself (Lab 3).
        if getattr(env, "_physics_handles_decimation", False):
            substeps, counter_increment, update_dt = 1, env.cfg.decimation, env.step_dt
        else:
            substeps, counter_increment, update_dt = env.cfg.decimation, 1, env.physics_dt
        counter = env._sim_step_counter  # local copy: the episode's counter must not advance
        for row in np.asarray(actions, dtype=np.float32):
            action = torch.as_tensor(row, device=env.device).unsqueeze(0)
            env.action_manager.process_action(action)
            for _ in range(substeps):
                counter += counter_increment
                env.action_manager.apply_action()
                env.scene.write_data_to_sim()
                env.sim.step(render=False)
                if counter % env.cfg.sim.render_interval == 0 and is_rendering:
                    env.sim.render(**render_kwargs)
                env.scene.update(dt=update_dt)
            for camera in self.cameras:
                frames[camera].append(self._read_camera(camera))
            if path is not None:
                path.append(self._snapshot())

    def _read_camera(self, camera: str) -> np.ndarray:
        image = as_torch(self.env.scene.sensors[camera].data.output["rgb"])[0]
        return image[..., :3].detach().cpu().numpy().astype(np.uint8)

    def _restore(self, snapshot: _Snapshot, *, rerender: bool = True) -> None:
        env = self.env
        env.scene.reset_to(snapshot.scene_state, env_ids=None, is_relative=False)
        for name, (position, velocity, effort) in snapshot.joint_targets.items():
            _set_joint_targets(env.scene.articulations[name], position, velocity, effort)
        env.scene.write_data_to_sim()
        env.sim.forward()
        # The next env.step renders anyway, so forcing a followed state skips the re-renders.
        for _ in range(_rerenders_on_reset(env) if rerender else 0):
            env.sim.render()
        env.action_manager.action[:] = snapshot.action
        env.action_manager.prev_action[:] = snapshot.prev_action
