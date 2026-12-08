# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Action-CFG null branch of ``OmniMoTModel._get_velocity``: which action blocks get the null sentinel.

Runs the real method on a bare instance whose packer records the action tokens it is handed and stops there, so no
network, tokenizer or GPU is involved.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.model.vfm.omni_mot_model import OmniMoTModel
from cosmos_framework.model.vfm.utils.data_and_condition import GenerationDataClean

pytestmark = [pytest.mark.level(0), pytest.mark.gpus(0)]

RAW_DIM, MAX_DIM = 7, 16


class _Packed(Exception):
    """Raised by the fake packer once it has recorded what _get_velocity would pack."""


def _model(seen: dict) -> OmniMoTModel:
    model = object.__new__(OmniMoTModel)
    model.config = SimpleNamespace(action_gen=True, sound_gen=False)
    model._derive_include_end_of_generation_token = lambda: False

    def pack(sequence_plans, text_tokens, gen_data, timesteps, **kw):
        seen["action"] = [t.clone() for t in gen_data.x0_tokens_action]
        seen["vision"] = [t.clone() for t in gen_data.x0_tokens_vision]
        raise _Packed

    model._pack_input_sequence = pack
    return model


def _pack_actions(null_action: bool, scope: str = "all", n_items: int = 3):
    """One multi-item sample: ``n_items`` vision items + ``n_items`` action blocks (calib..., history, current+future),
    the action values baked into noise_x the way the sampler carries conditioning actions."""
    torch.manual_seed(0)
    vision = [torch.randn(4, 1, 2, 2) for _ in range(n_items)]
    actions = []
    for j in range(n_items):
        a = torch.zeros(4, MAX_DIM)
        a[:, :RAW_DIM] = torch.rand(4, RAW_DIM) + 0.5  # real deltas, gripper in (0.5, 1.5): never the -1 sentinel
        actions.append(a)
    gdc = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[v.clone() for v in vision],
        num_vision_items_per_sample=[n_items],
        x0_tokens_action=[a.clone() for a in actions],
        num_action_items_per_sample=[n_items],
        raw_action_dim=[torch.tensor(RAW_DIM)],
        fps_action=torch.tensor([15.0] * n_items),
        action_domain_id=[torch.tensor(0)],
    )
    noise_x = [torch.cat([v.flatten() for v in vision] + [a.flatten() for a in actions])]
    seen: dict = {}
    with pytest.raises(_Packed):
        OmniMoTModel._get_velocity(
            _model(seen),
            noise_x=noise_x,
            timestep=torch.tensor([[500.0]]),
            text_tokens=[[1, 2]],
            sequence_plans=[SimpleNamespace(has_action=True, has_sound=False)],
            gen_data_clean=gdc,
            null_action=null_action,
            null_action_scope=scope,
        )
    return actions, vision, seen


def _sentinel() -> torch.Tensor:
    s = torch.zeros(4, MAX_DIM)
    s[:, RAW_DIM - 1] = -1.0
    return s


def test_real_branch_packs_every_action_unchanged() -> None:
    actions, vision, seen = _pack_actions(null_action=False, scope="last")
    for got, want in zip(seen["action"], actions):
        torch.testing.assert_close(got, want)
    for got, want in zip(seen["vision"], vision):
        torch.testing.assert_close(got, want)


def test_scope_all_nulls_every_block() -> None:
    """scope='all' (the default): calibration and history actions get the sentinel too (never seen in training)."""
    _, _, seen = _pack_actions(null_action=True, scope="all")
    for got in seen["action"]:
        torch.testing.assert_close(got, _sentinel())


def test_scope_last_nulls_only_the_future_driving_action() -> None:
    """A training-time action dropout that nulls ONLY the generated item's action keeps the calibration / history
    actions real. scope='last' reproduces exactly that pack."""
    actions, vision, seen = _pack_actions(null_action=True, scope="last")
    for got, want in zip(seen["action"][:-1], actions[:-1]):
        torch.testing.assert_close(got, want)
    torch.testing.assert_close(seen["action"][-1], _sentinel())
    for got, want in zip(seen["vision"], vision):  # the null only ever touches actions
        torch.testing.assert_close(got, want)


def test_single_item_sample_is_the_same_under_both_scopes() -> None:
    _, _, seen_all = _pack_actions(null_action=True, scope="all", n_items=1)
    _, _, seen_last = _pack_actions(null_action=True, scope="last", n_items=1)
    torch.testing.assert_close(seen_all["action"][0], seen_last["action"][0])
    torch.testing.assert_close(seen_last["action"][0], _sentinel())


def test_generate_rejects_an_unknown_scope_before_doing_anything() -> None:
    model = object.__new__(OmniMoTModel)  # nothing set up: the check must come first
    with pytest.raises(ValueError, match="action_null_scope"):
        OmniMoTModel.generate_samples_from_batch(model, {}, seed=[0], action_null_scope="target")
