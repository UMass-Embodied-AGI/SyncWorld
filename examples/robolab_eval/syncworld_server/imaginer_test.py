# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from syncworld_server import _synthetic, imaginer, multiview, rollout, server

CAMS = list(_synthetic.CAMERAS)
TIMING_KEYS = ["prepare_s", "generate_s", "rounds", "frames_in", "history_real", "calibration", "seed", "total_s",
               "command", "commands_clipped"]


class FakeEv:
    """The official eval functions the imaginer uses (same contracts, no model; checked by the probe below)."""

    @staticmethod
    def _to_u8(x):
        return ((x.clamp(-1, 1) + 1) / 2 * 255.0).round().clamp(0, 255).to(torch.uint8)

    @staticmethod
    def build_fdm_batch_multiitem(model, items_v, items_a, caption, device, fps=15.0):
        return {"video": [items_v], "action": [items_a], "caption": caption, "fps": fps}

    @staticmethod
    def build_null_calib_items(args, device, ep_frames):
        C, h, w = (int(s) for s in ep_frames.shape[1:4])
        vids = [torch.zeros((C, args.calib_seg_len, h, w), dtype=torch.uint8) for _ in range(args.calib_segments)]
        acts = [torch.zeros((args.calib_seg_len - 1, 7)) for _ in range(args.calib_segments)]
        return vids, acts

    @staticmethod
    def history_indices(start, total, num_history_frames, stride):
        from cosmos_framework.data.vfm.action.datasets.gripperhead_fdm_dataset import (
            build_padded_sparse_history_indices,
        )

        T, H, S = int(total), int(num_history_frames), max(1, int(stride))

        def clamp(x):
            return max(0, min(int(x), T - 1))

        anchor = clamp(start)
        idx = build_padded_sparse_history_indices(anchor=anchor, num_history_frames=H, history_frame_stride=S,
                                                  num_real_frames=min(H, anchor // S))
        return [clamp(i) for i in idx]


class StubModel:
    """Returns the current+future item shifted by the round count, so write-back is visible."""

    def __init__(self):
        self.calls = []
        self.outputs = []

    def generate_samples_from_batch(self, batch, **kwargs):
        self.calls.append((batch, kwargs))
        cf = batch["video"][0][-1].float()
        out = (cf + 10.0 * len(self.calls)).clamp(0, 255) / 127.5 - 1.0
        self.outputs.append(out)
        return {"vision": [out]}

    def decode(self, latent):
        return latent.unsqueeze(0)


def make(command_calibration="clip"):
    model = StubModel()
    return imaginer.SyncWorldImaginer(model, FakeEv, cameras=CAMS, command_calibration=command_calibration,
                                      model_name="ckpt", device="cpu"), model


def request(L, n, *, hw=(36, 64), calibration=None, seed=0):
    arrays = _synthetic.request_arrays(L, n, seed=seed)
    for k, cam in enumerate(CAMS):
        arrays["frames__" + cam] = _synthetic.frames(L, *hw, seed=seed + k)
    if calibration is not None:
        arrays["calibration_dir"] = np.asarray(str(calibration))
    return arrays


@pytest.fixture
def clip(tmp_path, monkeypatch):
    Tc = _synthetic.write_calibration_clip(tmp_path / "clip")
    monkeypatch.setattr(multiview, "read_video", lambda path: _synthetic.clip_frames(path, Tc))
    return tmp_path / "clip"


def test_null_calibration_reply_and_timing():
    im, model = make()
    reply, timing = im.imagine(request(4, 7))
    assert list(timing) == TIMING_KEYS
    assert timing["calibration"] == 0.0 and timing["rounds"] == 1.0 and timing["frames_in"] == 4.0
    assert timing["history_real"] == 1.0 and timing["command"] == 1.0
    assert reply["canvas"].shape == (7, 384, 1536, 3) and reply["canvas"].dtype == np.uint8
    for cam, (x0, _, w, _) in zip(CAMS, multiview.SLOTS):
        assert np.array_equal(reply["frames__" + cam], reply["canvas"][:, :, x0:x0 + w])
    batch, kwargs = model.calls[0]
    assert kwargs == rollout.ConditioningConfig().generate_kwargs()
    assert batch["caption"] == rollout.CAPTION
    vids, acts = batch["video"][0], batch["action"][0]
    assert len(vids) == 14 and all(int(v.max()) == 0 for v in vids[:12])
    assert vids[12].shape == (3, 25, 384, 1536) and vids[13].shape == (3, 17, 384, 1536)
    assert acts[12].shape == (24, 7) and acts[13].shape == (16, 7)


def test_two_rounds_write_back():
    im, model = make()
    reply, timing = im.imagine(request(3, 32))
    assert timing["rounds"] == 2.0 and len(model.calls) == 2 and reply["canvas"].shape[0] == 32
    second_current = model.calls[1][0]["video"][0][-1][:, 0]  # round 2's current frame = round 1's last prediction
    assert np.array_equal(second_current.permute(1, 2, 0).numpy(), reply["canvas"][15])
    # round 2's history item reads the written-back frames: indices >= L - 1 hold round 1's decoded window
    L, P = 3, im.config.num_pred_frames
    first = FakeEv._to_u8(model.outputs[0].clamp(-1, 1))  # (C, P + 1, H, W): round 1's window, current included
    hist_idx = FakeEv.history_indices(L - 1 + P, L + 2 * P, 25, 3)
    hist_item = model.calls[1][0]["video"][0][-2]
    ep_last = model.calls[0][0]["video"][0][-1][:, 0]  # the last real frame (round 1's current frame)
    written = [j for j, i in enumerate(hist_idx) if i >= L - 1]
    assert len(written) > 1 and len(written) < len(hist_idx)
    for j, i in enumerate(hist_idx):
        if i >= L - 1:
            assert np.array_equal(hist_item[:, j].numpy(), first[:, i - (L - 1)].numpy()), (j, i)
            assert not np.array_equal(hist_item[:, j].numpy(), ep_last.numpy())


def test_clip_calibration_and_cache(clip):
    im, model = make()
    _, timing = im.imagine(request(4, 7, calibration=clip))
    assert timing["calibration"] == 1.0
    vids, acts = model.calls[0][0]["video"][0], model.calls[0][0]["action"][0]
    assert all(v.shape == (3, 5, 384, 1536) and v.dtype == torch.uint8 and int(v.max()) > 0 for v in vids[:12])
    assert all(a.shape == (4, 7) for a in acts[:12]) and float(acts[0][:, 0].sum()) > 0  # x+ stroke moves +x
    assert len(im.calib_cache) == 1
    im.imagine(request(4, 7, calibration=clip, seed=1))
    assert len(im.calib_cache) == 1


def test_server_null_calibration_ignores_clip(clip):
    im, model = make("null")
    _, timing = im.imagine(request(4, 7, calibration=clip))
    assert timing["calibration"] == 0.0 and not im.calib_cache


@pytest.mark.parametrize("mutate, message", [
    (lambda a: a.update(action_source=np.asarray("pose")), "command-trained checkpoints only"),
    (lambda a: a.pop("commanded_poses"), "commanded_poses"),
    (lambda a: a.pop("plan_targets"), "plan_targets"),
    (lambda a: a.update(gripper_open=a["gripper_open"][:-1]), "inconsistent request"),
    (lambda a: a.update(calibration_dir=np.asarray("/nonexistent/clip")), "not a directory"),
])
def test_request_errors(mutate, message):
    im, model = make()
    arrays = request(4, 7)
    mutate(arrays)
    with pytest.raises(ValueError, match=message):
        im.imagine(arrays)
    assert not model.calls


def test_clip_errors(clip):
    im, _ = make()
    (clip / "commanded_matrix.npy").unlink()
    with pytest.raises(ValueError, match="commanded_matrix.npy"):
        im.imagine(request(4, 7, calibration=clip))
    empty = clip.parent / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="holds no files"):
        im.imagine(request(4, 7, calibration=empty))


def test_sparse_frames():
    im, _ = make()
    L, n = 40, 7
    need = sorted(set(FakeEv.history_indices(L - 1, L, im.config.num_history_frames, im.config.history_frame_stride))
                  | {L - 1})
    frames = {r: _synthetic.frames(L, 4, 4, seed=k) for k, r in enumerate(multiview.ROLES)}
    sparse = {r: f[need] for r, f in frames.items()}
    dense = im._dense_frames(sparse, np.asarray(need), L, n)
    for r in multiview.ROLES:
        assert np.array_equal(dense[r][need], frames[r][need]) and len(dense[r]) == L
    with pytest.raises(ValueError, match="read by the history but were not sent"):
        im._dense_frames({r: f[1:] for r, f in sparse.items()}, np.asarray(need[1:]), L, n)
    with pytest.raises(ValueError, match="must rise to the last"):
        im._dense_frames(sparse, np.asarray(need[::-1]), L, n)
    with pytest.raises(ValueError, match="read by the history"):
        im._dense_frames(sparse, np.asarray(need), L, 20)  # round 2 reads frames of the window too


def test_canvas_is_the_training_tiler():
    from cosmos_framework.data.vfm.action import multiview_eval

    im, _ = make()
    frames = {role: _synthetic.frames(5, h, w, seed=k)
              for k, (role, (h, w)) in enumerate(zip(multiview.ROLES, [(72, 128), (60, 80), (90, 60)]))}
    canvas = multiview_eval.tile_frames(multiview_eval.build_multiview_eval(), frames)[0]  # (C, T, H, W) uint8
    expected = canvas.permute(1, 0, 2, 3).float().div(255.0).mul(2).sub(1)
    assert torch.equal(im._canvas(frames), expected)


def test_conditioning_record():
    im, _ = make()
    cond = im.conditioning()
    assert cond["sampling"] == [5.0, "last", 20, 5.0, 0] and cond["history"] == [25, 3, "train"]
    assert cond["calibration"] == [12, 5, 3, False] and cond["commands"]["calibration"] == "clip"
    assert cond["roles"] == dict(zip(CAMS, multiview.ROLES)) and cond["canvas_wh"] == [1536, 384]


# Runs in a child process (the official script's import runs ``init_script()``); checks that FakeEv keeps the official
# eval functions' contracts, so the stubbed tests above stay meaningful when the official code changes, and pins the
# history indices and caption the server takes from it.
OFFICIAL_PROBE = """
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import torch

import cosmos_framework
from syncworld_server import imaginer, rollout, server
from syncworld_server.imaginer_test import FakeEv

assert server.REPO_ROOT.resolve() in __import__("pathlib").Path(cosmos_framework.__file__).resolve().parents
ev = server.load_official_eval()
fdm = inspect.signature(ev.build_fdm_batch_multiitem).parameters
assert list(fdm)[:5] == ["model", "video_u8_list", "action_list", "caption", "device"] and "fps" in fdm, fdm
assert list(inspect.signature(ev.build_null_calib_items).parameters) == ["args", "device", "ep_frames"]
x = torch.linspace(-1.3, 1.3, 3 * 5 * 4 * 6).reshape(3, 5, 4, 6)
assert torch.equal(ev._to_u8(x), FakeEv._to_u8(x)) and ev._to_u8(x).dtype == torch.uint8
args = imaginer._NullCalibArgs(imaginer.ConditioningConfig())
ep = torch.zeros(9, 3, 8, 12)
got, want = ev.build_null_calib_items(args, "cpu", ep), FakeEv.build_null_calib_items(args, "cpu", ep)
for a, b in zip(got[0] + got[1], want[0] + want[1], strict=True):
    assert a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b), (a.shape, b.shape, a.dtype, b.dtype)
tok = SimpleNamespace(apply_chat_template=lambda conv, **kw: [7, 8, 9])
model = SimpleNamespace(config=SimpleNamespace(max_action_dim=32), vlm_tokenizer=tok,
                        vlm_config=SimpleNamespace(use_system_prompt=False), input_video_key="video",
                        input_caption_key="ai_caption")
vids = [torch.randint(0, 255, (3, t, 8, 12), dtype=torch.uint8) for t in (5, 25, 17)]
acts = [torch.randn(t - 1, 7) for t in (5, 25, 17)]
batch = ev.build_fdm_batch_multiitem(model, vids, acts, "a caption", "cpu", fps=15.0)
assert all(torch.equal(a, b) for a, b in zip(batch["video"][0], vids, strict=True))
assert all(a.shape == (len(b), 32) and torch.equal(a[:, :7], b) and not a[:, 7:].any()
           for a, b in zip(batch["action"][0], acts, strict=True))
assert [int(d) for d in batch["raw_action_dim"][0]] == [7, 7, 7] and batch["ai_caption"] == ["a caption"]
assert float(batch["fps"][0]) == 15.0 and batch["text_token_ids"][0].tolist() == [[7, 8, 9]]
for start in range(-2, 260):
    for total in (1, 2, 17, 76, 91, 200):
        assert ev.history_indices(start, total, 25, 3) == FakeEv.history_indices(start, total, 25, 3), (start, total)
goldens = json.loads((Path(imaginer.__file__).parent / "testdata" / "goldens.json").read_text())
for start, indices in goldens["history_start_to_indices"].items():
    assert ev.history_indices(int(start), int(start) + 17, 25, 3) == indices, start
assert ev.history_indices(0, 1, 25, 3) == [0] * 25
assert ev.history_indices(7, 8, 25, 3) == [1, 4] + [4] * 23
assert ev.history_indices(80, 97, 25, 3) == list(range(5, 80, 3))
assert ev.history_indices(200, 50, 25, 3) == list(range(1, 49, 3)) + [46] * 9  # start clamped to 49
assert ev.eval_caption(16, 15.0, 384, 1536) == rollout.CAPTION
print("OFFICIAL CONTRACTS OK")
"""


def test_official_eval_contracts():
    env = {k: v for k, v in os.environ.items() if k not in server.TORCHRUN_VARS}
    component = str(Path(__file__).resolve().parent.parent)
    env.update(PYTHONPATH=os.pathsep.join([str(server.REPO_ROOT), component]), PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES="")
    run = subprocess.run([sys.executable, "-B", "-c", OFFICIAL_PROBE], capture_output=True, text=True, env=env,
                         timeout=300, cwd=component)
    assert run.returncode == 0 and "OFFICIAL CONTRACTS OK" in run.stdout, run.stdout[-2000:] + run.stderr[-4000:]
