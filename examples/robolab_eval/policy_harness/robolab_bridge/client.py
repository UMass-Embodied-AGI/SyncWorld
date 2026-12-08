# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""RoboLab inference client that runs the harness agent at every replanning point."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from robolab.eval import InferenceClient

from policy_harness.astra import AstraAgent, Observation, StepHistory
from policy_harness.robolab_bridge.oracle import RoboLabOracle
from policy_harness.world_model import EpisodeFrames


class HarnessClient(InferenceClient):
    """Replans when the committed plan is used up; each plan may be imagined before it is executed."""

    def __init__(
        self,
        agent: AstraAgent,
        *,
        cameras: Sequence[str],
        episode_prefix: str,
        history: StepHistory,
        oracle: RoboLabOracle | None = None,
        frames: EpisodeFrames | None = None,
    ) -> None:
        super().__init__()
        self.agent = agent
        self.cameras = list(cameras)
        self.episode_prefix = episode_prefix
        self.oracle = oracle
        # Real frames with their measured poses, commanded targets and gripper states, for a world-model imaginer.
        self.frames = frames
        # Every step's images and proprioception, for the t-14 / t-7 / t observations.
        self.history = history
        # --neutral-trace-names: the runner names each run's agent episode (its trace directory); None keeps
        # <episode_prefix>_run<episode index>.
        self.trace_name: str | None = None
        self._episode_idx: int | None = None
        self._step = 0
        # (candidate key or None, executed rows, executed prefix length or None) of the last commit.
        self._last_commit: tuple[str | None, np.ndarray, int | None] | None = None

    def begin_episode(self, episode_idx: int) -> None:
        super().begin_episode(episode_idx)
        self._episode_idx = episode_idx
        self._step = 0
        self._last_commit = None
        if self.oracle is not None:
            self.oracle.clear()
        if self.frames is not None:
            self.frames.clear()
        self.history.clear()

    def infer(self, obs: Any, instruction: str, *, env_id: int = 0) -> dict:
        if env_id != 0:
            raise ValueError("the harness client supports a single environment")
        if self.agent.trace is None:
            episode_name = self.trace_name or f"{self.episode_prefix}_run{self._episode_idx}"
            self.agent.start_episode(instruction, episode_name)
        if self.frames is not None:
            proprio = obs["proprio_obs"]
            self.frames.record(
                {camera: self._to_numpy(obs["image_obs"][camera], env_id) for camera in self.frames.cameras},
                self._to_numpy(proprio["ee_pos"], env_id),
                self._to_numpy(proprio["ee_quat"], env_id),
                float(np.asarray(self._to_numpy(proprio["gripper_pos"], env_id)).reshape(-1)[0]),
            )
        self.history.record(
            self._step,
            {camera: self._to_numpy(obs["image_obs"][camera], env_id) for camera in self.history.cameras},
            {key: self._to_numpy(value, env_id) for key, value in obs["proprio_obs"].items()},
        )
        result = super().infer(obs, instruction, env_id=env_id)
        if self.frames is not None:
            self.frames.executed(result["action"])
        if self.oracle is not None:
            self.oracle.force(self._counters[env_id] - 1)  # index of the action about to be executed
        self._step += 1
        return result

    def reset(self, *, env_id: int | None = None) -> None:
        super().reset(env_id=env_id)
        self.agent.end_episode()

    def _needs_refresh(self, env_id: int) -> bool:
        return env_id not in self._chunks or self._counters[env_id] >= len(self._chunks[env_id])

    def _extract_observation(self, raw_obs: Any, *, env_id: int = 0) -> dict:
        images = {camera: self._to_numpy(raw_obs["image_obs"][camera], env_id)[..., :3] for camera in self.cameras}
        proprio = raw_obs["proprio_obs"]
        return {
            "images": images,
            "ee_position_m": self._to_numpy(proprio["ee_pos"], env_id),
            "ee_quat_wxyz": self._to_numpy(proprio["ee_quat"], env_id),
            "raw_obs": raw_obs,
        }

    def _pack_request(self, extracted_obs: dict, instruction: str) -> Observation:
        return Observation(
            images=extracted_obs["images"],
            step=self._step,
            ee_position_m=extracted_obs["ee_position_m"],
            ee_quat_wxyz=extracted_obs["ee_quat_wxyz"],
            history=self.history.sample(),
        )

    def _query_server(self, request: Observation) -> np.ndarray:
        if self.oracle is not None and self._last_commit is not None and self.agent.trace is not None:
            candidate, executed, prefix = self._last_commit
            error = self.oracle.replay_error(candidate, executed, prefix)
            if error is not None:
                self.agent.trace.log("oracle_replay_error", step=self._step, candidate=candidate, **error)
        actions = self.agent.act(request)
        candidate = self.agent.committed_candidate
        prefix = getattr(self.agent, "committed_prefix_steps", None)
        self._last_commit = (candidate, actions, prefix)
        if self.oracle is not None and self.agent.trace is not None:
            followed = self.oracle.follow(candidate, actions, prefix)
            self.agent.trace.log("oracle_follow", step=self._step, candidate=candidate, followed=followed,
                                 **({"prefix_steps": prefix} if prefix is not None else {}))
        return actions

    def _unpack_response(self, response: np.ndarray) -> np.ndarray:
        return response

    def _build_visualization(self, extracted_obs: dict) -> np.ndarray | None:
        return extracted_obs["images"].get(self.cameras[0])
