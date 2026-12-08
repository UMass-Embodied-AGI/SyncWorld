# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import numpy as np
import pytest
from policy_harness.robolab_bridge.oracle import RoboLabOracle, _action_key, _Imagined

pytestmark = [pytest.mark.level(0), pytest.mark.gpus(0)]


def oracle_with(actions, path):
    oracle = object.__new__(RoboLabOracle)  # no simulator: only the bookkeeping of follow / force / replay
    oracle.follow_imagination = True
    oracle._following = None
    oracle._imagined = {"d001/c1": _Imagined(_action_key(actions), {}, path, actions.copy())}
    restored = []
    oracle._restore = lambda snapshot, rerender=True: restored.append(snapshot)
    return oracle, restored


def test_a_prefix_follows_only_its_own_imagined_steps():
    actions = np.arange(16 * 8, dtype=np.float32).reshape(16, 8)
    oracle, restored = oracle_with(actions, [f"s{i}" for i in range(1, 17)])
    executed = np.concatenate([actions[:4], np.repeat(actions[3:4], 12, axis=0)])
    assert oracle.follow("d001/c1", executed, prefix_steps=4)
    for index in range(16):
        oracle.force(index)
    assert restored == ["s1", "s2", "s3", "s4"]  # the hold after the prefix runs freely
    assert oracle.replay_error("d001/c1", executed, prefix_steps=4) is None
    oracle, _ = oracle_with(actions, [f"s{i}" for i in range(1, 17)])
    with pytest.raises(ValueError, match="differ"):
        oracle.follow("d001/c1", executed + 1.0, prefix_steps=4)
    with pytest.raises(ValueError, match="differ"):
        oracle.follow("d001/c1", executed)  # without the prefix length it is not the imagined plan

