# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import numpy as np
import torch

from syncworld_server import _synthetic, robolab_commands, rollout
from syncworld_server.imaginer_test import FakeEv

CONFIG = rollout.ConditioningConfig()


def test_frozen_settings():
    assert CONFIG.generate_kwargs() == {"guidance": 1.0, "action_guidance": 5.0, "seed": [0], "num_steps": 20,
                                        "shift": 5.0, "action_null_scope": "last"}
    assert CONFIG.encode_exact_durations == [5, 17, 25]
    assert CONFIG.history_span == 75


class _Ev(FakeEv):
    @staticmethod
    def build_fdm_batch_multiitem(model, items_v, items_a, caption, device, fps=15.0):
        return {"video": items_v, "action": items_a, "caption": caption, "fps": fps}


class _Model:
    def __init__(self):
        self.calls = []

    def generate_samples_from_batch(self, batch, **kwargs):
        self.calls.append((batch, kwargs))
        return {"vision": [batch["video"][-1].float() / 127.5 - 1.0]}

    def decode(self, latent):
        return latent.unsqueeze(0)


def test_gen_window_items_and_kwargs():
    L, n = 30, 16
    req = _synthetic.request_arrays(L, n)
    total = L + 16 - 1
    cmds = robolab_commands.request_commands(req["poses"], req["commanded_poses"], req["gripper_open"],
                                             req["plan_targets"], req["plan_gripper_open"], total=total)
    ep = torch.linspace(-1, 1, (total + 1) * 3 * 8 * 12).reshape(total + 1, 3, 8, 12)
    calib_v = [torch.zeros((3, 5, 8, 12), dtype=torch.uint8)] * 12
    calib_a = [torch.zeros((4, 7))] * 12
    model = _Model()
    pred = rollout.gen_window(_Ev, model, ep, ep.clone(), cmds, "cap", calib_v, calib_a, L - 1, CONFIG, "cpu")
    batch, kwargs = model.calls[0]
    assert kwargs == CONFIG.generate_kwargs()
    assert len(batch["video"]) == 14 and batch["caption"] == "cap" and batch["fps"] == 15.0
    hist = FakeEv.history_indices(L - 1, total + 1, CONFIG.num_history_frames, CONFIG.history_frame_stride)
    assert torch.equal(batch["video"][12], _Ev._to_u8(torch.stack([ep[i] for i in hist], dim=1)))
    assert np.array_equal(batch["action"][12].numpy(), cmds.item(hist))
    assert np.array_equal(batch["action"][13].numpy(), cmds.item(list(range(L - 1, L + 16))))
    assert pred.shape == (17, 8, 12, 3) and pred.dtype == np.uint8
    assert np.array_equal(pred, batch["video"][13].permute(1, 2, 3, 0).numpy())
