# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The world-model server (examples/robolab_eval/syncworld_server) imports examples/eval_gripperhead_fdm_rollout.py as
a module: its import must run ``init_script()``, and ``load_model`` / ``build_fdm_batch_multiitem`` / ``_to_u8`` /
``build_null_calib_items`` keep their names, signatures and semantics."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent / "eval_gripperhead_fdm_rollout.py"

# Runs in a child process: the import really runs init_script(), which configures the whole process.
CHILD = r"""
import importlib.util, inspect, sys
from types import SimpleNamespace

import torch

import cosmos_framework.inference.common.init as init

called = []
orig = init.init_script
init.init_script = lambda *a, **k: (called.append(1), orig(*a, **k))[1]
spec = importlib.util.spec_from_file_location("eval_gripperhead_fdm_rollout", sys.argv[1])
ev = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ev
spec.loader.exec_module(ev)
assert called == [1], "init_script() must run at import"

p = inspect.signature(ev.load_model).parameters
assert list(p)[:2] == ["checkpoint", "base_config_dir"]
assert {k: p[k].default for k in ("vae_path", "qwen_assets", "compile_enabled")} == {
    "vae_path": "", "qwen_assets": "", "compile_enabled": False}
p = inspect.signature(ev.build_fdm_batch_multiitem).parameters
assert list(p)[:5] == ["model", "video_u8_list", "action_list", "caption", "device"] and p["fps"].default == 15.0
assert list(inspect.signature(ev.build_null_calib_items).parameters) == ["args", "device", "ep_frames"]

x = torch.linspace(-1.2, 1.2, 2 * 3 * 4 * 5).reshape(2, 3, 4, 5)
u = ev._to_u8(x)
assert u.dtype == torch.uint8 and int(u.min()) == 0 and int(u.max()) == 255
assert torch.equal(u, ((x.clamp(-1, 1) + 1) / 2 * 255.0).round().to(torch.uint8))

args = SimpleNamespace(calib_seg_len=5, calib_segments=12, action_rot_format="euler_xyz")
vids, acts = ev.build_null_calib_items(args, "cpu", torch.zeros(30, 3, 384, 1536))
assert len(vids) == len(acts) == 12
assert all(v.shape == (3, 5, 384, 1536) and v.dtype == torch.uint8 and int(v.max()) == 0 for v in vids)
assert all(a.shape == (4, 7) and a.dtype == torch.float32 and float(a.abs().sum()) == 0 for a in acts)


class Tok:
    def apply_chat_template(self, conv, **kw):
        return [len(conv[-1]["content"])]


model = SimpleNamespace(config=SimpleNamespace(max_action_dim=32), input_video_key="video",
                        input_caption_key="ai_caption", vlm_tokenizer=Tok(),
                        vlm_config=SimpleNamespace(use_system_prompt=False))
items = [torch.zeros(3, 5, 8, 24, dtype=torch.uint8), torch.zeros(3, 17, 8, 24, dtype=torch.uint8)]
b = ev.build_fdm_batch_multiitem(model, items, [torch.ones(4, 7), torch.ones(16, 7)], "cap", "cpu", fps=15.0)
assert [a.shape for a in b["action"][0]] == [(4, 32), (16, 32)] and float(b["action"][0][1][:, 7:].sum()) == 0
assert b["mode"] == ["forward_dynamics"] and b["ai_caption"] == ["cap"] and "is_preprocessed" not in b
assert not b["sequence_plan"][0].share_vision_temporal_positions
print("CONTRACT_OK")
"""


@pytest.mark.L0
def test_server_contract_in_a_fresh_process(tmp_path) -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(k, None)
    proc = subprocess.run([sys.executable, "-c", CHILD, str(SCRIPT)], cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=600)
    assert proc.returncode == 0 and "CONTRACT_OK" in proc.stdout, proc.stdout[-3000:] + proc.stderr[-3000:]
