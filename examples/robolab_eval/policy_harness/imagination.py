# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The imagination tool interface shared by the simulator oracle and the world-model client.

An imaginer receives the current state implicitly (the oracle reads it from the simulator; a world model
receives it as its conditioning frames) and a sequence of control actions, and returns the camera frames
it predicts for each executed control step. The harness only ever shows these frames to the policy; no
privileged state crosses this interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class ImaginationError(RuntimeError):
    """An imaginer could not produce a preview, e.g. its world-model server failed. The agent tells the policy and
    finishes the decision without previews instead of ending the episode."""


@dataclass
class Imagination:
    """Predicted frames per camera, one RGB ``uint8`` frame per executed control step."""

    frames: dict[str, list[np.ndarray]]
    source: str
    diagnostics: dict[str, float] = field(default_factory=dict)

    @property
    def num_steps(self) -> int:
        lengths = {len(frames) for frames in self.frames.values()}
        if len(lengths) != 1:
            raise ValueError(f"cameras disagree on the number of frames: {sorted(lengths)}")
        return lengths.pop()


class Imaginer(Protocol):
    """Predicts the camera frames that executing ``actions`` would produce from the current state.

    ``candidate_key`` names the candidate within the episode (decision and candidate ID); an imaginer that keeps
    its rollouts, such as the oracle, stores them under it, because equal actions need not have equal outcomes.
    """

    source: str

    def imagine(
        self, actions: np.ndarray, *, context_frames: dict[str, np.ndarray], candidate_key: str
    ) -> Imagination: ...
