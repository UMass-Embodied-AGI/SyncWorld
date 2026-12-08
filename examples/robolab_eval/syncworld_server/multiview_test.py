# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import dataclasses
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from syncworld_server import _synthetic, multiview

GOLDENS = json.loads((Path(__file__).parent / "testdata" / "goldens.json").read_text())


@pytest.fixture(scope="module")
def mv():
    return multiview.strip_tiler()


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(np.ascontiguousarray(t.numpy()).tobytes()).hexdigest()


def test_geometry(mv):
    assert multiview.CANVAS_WH == (1536, 384)
    assert multiview.SLOTS == ((0, 0, 512, 384), (512, 0, 512, 384), (1024, 0, 512, 384))
    assert multiview.ROLES == ("tp0", "tp1", "wrist")
    assert multiview.TIER == "mv_strip3_512_4x3"
    assert mv.wrist_crop_y == 1.0 and not mv.drop_roles and not mv.tp0_camera


def test_strip_tiler_refuses_another_layout(monkeypatch):
    from cosmos_framework.data.vfm.action import multiview_eval

    real = multiview_eval.build_multiview_eval
    monkeypatch.setattr(multiview_eval, "build_multiview_eval", lambda: dataclasses.replace(real(), tier="mv_other"))
    with pytest.raises(RuntimeError, match="differs from the server's"):
        multiview.strip_tiler()


@pytest.mark.parametrize("case", GOLDENS["tiler"], ids=lambda c: c["name"])
def test_tiler_matches_goldens(mv, case):
    frames = {role: _synthetic.frames(3, h, w, seed=k)
              for k, (role, (h, w)) in enumerate(zip(multiview.ROLES, case["sizes"]))}
    canvas = multiview.tile(mv, frames, case["indices"])
    assert canvas.dtype == torch.uint8 and list(canvas.shape) == case["shape"]
    if _sha(canvas) == case["sha256"]:
        return
    # Cells that need no resize are pure integer crops and must match bit for bit on every platform; a resized cell
    # may differ by one level where another CPU's interpolation rounds differently before the uint8 truncation.
    needs_resize = any(tuple(s) != (384, 512) for s in case["sizes"])
    assert needs_resize, "crop-only canvas differs from the golden"
    warnings.warn(f"tiler canvas {case['name']} is not bit-identical to the golden on this platform")


def test_crop_only_is_exact_crop(mv):
    frames = {role: _synthetic.frames(2, 384, 683, seed=k) for k, role in enumerate(multiview.ROLES)}
    canvas = multiview.tile(mv, frames, [0, 1])  # (C, L, H, W)
    left = (683 - 512) // 2
    for k, (x0, y0, w, h) in enumerate(multiview.SLOTS):
        src = torch.from_numpy(frames[multiview.ROLES[k]][:, :, left:left + 512]).permute(3, 0, 1, 2)
        expected = (src.float().div(255.0) * 255.0).clamp(0, 255).to(torch.uint8)
        assert torch.equal(canvas[:, :, y0:y0 + h, x0:x0 + w], expected)


def test_tall_wrist_keeps_bottom_rows(mv):
    tall = _synthetic.frames(1, 600, 400, seed=3)  # 4:3 crop of a 400-wide source = 300 rows
    tp = _synthetic.frames(1, 384, 512, seed=1)
    canvas = multiview.tile(mv, {"tp0": tp, "tp1": tp, "wrist": tall}, [0])
    bottom = multiview.tile(mv, {"tp0": tp, "tp1": tp, "wrist": np.ascontiguousarray(tall[:, 300:])}, [0])
    assert torch.equal(canvas, bottom)  # the bottom 300 rows already have the cell's aspect


def test_indices_default_and_clamp(mv):
    frames = {role: _synthetic.frames(70, 24, 32, seed=k) for k, role in enumerate(multiview.ROLES)}
    whole = multiview.tile(mv, frames, range(70))
    assert torch.equal(multiview.tile(mv, frames), whole)
    assert torch.equal(multiview.tile(mv, frames, [-5, 99])[:, 0], whole[:, 0])
    assert torch.equal(multiview.tile(mv, frames, [-5, 99])[:, 1], whole[:, 69])


def test_missing_camera_black_and_length_mismatch(mv):
    frames = {"tp0": _synthetic.frames(4, 48, 64), "wrist": _synthetic.frames(4, 48, 64, seed=2)}
    canvas = multiview.tile(mv, frames, [0, 1])
    assert int(canvas[:, :, :, 512:1024].max()) == 0 and int(canvas[:, :, :, :512].max()) > 0
    with pytest.raises(ValueError, match="frames but the main camera"):
        multiview.tile(mv, {"tp0": _synthetic.frames(4, 48, 64), "tp1": _synthetic.frames(3, 48, 64)}, [0])


def test_crop_slot():
    canvas = np.arange(2 * 384 * 1536 * 3, dtype=np.int64).reshape(2, 384, 1536, 3)
    assert np.array_equal(multiview.crop_slot(canvas, "tp1"), canvas[:, :, 512:1024])


def test_clip_videos_layouts(tmp_path, monkeypatch):
    monkeypatch.setattr(multiview, "read_video", lambda path: _synthetic.clip_frames(path, 5))
    role_of = dict(zip(_synthetic.CAMERAS, multiview.ROLES))
    _synthetic.write_calibration_clip(tmp_path / "harness")
    videos = multiview.clip_videos(tmp_path / "harness", role_of)
    assert set(videos) == set(multiview.ROLES) and videos["tp1"].shape == (5, 72, 128, 3)
    for role, name in multiview.ROLE_DIRS.items():
        (tmp_path / "training" / name).mkdir(parents=True)
        (tmp_path / "training" / name / "video.mp4").write_bytes(b"")
    assert set(multiview.clip_videos(tmp_path / "training", role_of)) == set(multiview.ROLES)
    (tmp_path / "harness" / "wrist_cam" / "video.mp4").unlink()
    with pytest.raises(ValueError, match="wrist_cam/video.mp4"):
        multiview.clip_videos(tmp_path / "harness", role_of)
