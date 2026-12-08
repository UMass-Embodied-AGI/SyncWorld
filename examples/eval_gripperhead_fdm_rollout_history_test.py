# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""examples/eval_gripperhead_fdm_rollout.py: the history items are the training ones.

Training (``GripperheadFDMDataset`` at ``is_train=False``) takes the ``min(H, anchor // stride)`` most recent sparse
frames before the anchor and repeats the LAST real one at the tail (the anchor itself when there is none). The eval
must build every history item -- each segment, each closed-loop round -- the same way.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_gripperhead_fdm_rollout_multiview_test import (  # noqa: E402
    FakeModel,
    load_eval_module,
    make_tree,
    run_main,
)

from cosmos_framework.data.vfm.action import multiview_eval as mve  # noqa: E402
from cosmos_framework.data.vfm.action.datasets import gripperhead_fdm_dataset_eval_tiler_test as fx  # noqa: E402
from cosmos_framework.data.vfm.action.datasets.gripperhead_fdm_dataset import (  # noqa: E402
    GripperheadFDMDataset,
    build_padded_sparse_history_indices,
)

GRID = ((25, 3), (9, 3), (5, 4), (25, 1), (1, 3), (9, 4), (13, 2))
LENGTHS = (1, 5, 40, 76, 320)


def training_rule(start: int, total: int, num_history: int, stride: int) -> list[int]:
    """Training's eval-mode history from its definition: the k = min(H, anchor // S) most recent sparse frames strictly
    before the anchor, then the last real one repeated; k == 0 -> the anchor repeated. A window past the end anchors
    on the clamped current frame."""
    anchor = max(0, min(int(start), total - 1))
    k = min(num_history, anchor // stride)
    real = [anchor - stride * (k - j) for j in range(k)]
    return real + [real[-1]] * (num_history - k) if real else [anchor] * num_history


@pytest.fixture(scope="module")
def ev():
    return load_eval_module()


@pytest.fixture
def videos(ev, monkeypatch):
    monkeypatch.setattr(GripperheadFDMDataset, "_read_video", staticmethod(fx.NoiseVideos()))
    monkeypatch.setattr(ev, "tokenize_caption", lambda caption, tok, is_video=False, use_system_prompt=False: [1])


@pytest.mark.L0
def test_history_is_the_training_rule_for_every_start(ev) -> None:
    for H, S in GRID:
        for T in LENGTHS:
            for start in range(0, T + 20):
                got = ev.history_indices(start, T, H, S)
                assert got == training_rule(start, T, H, S), (H, S, T, start)
                anchor = max(0, min(start, T - 1))
                assert got == build_padded_sparse_history_indices(
                    anchor=anchor, num_history_frames=H, history_frame_stride=S, num_real_frames=min(H, anchor // S))


@pytest.mark.L0
def test_the_first_window_repeats_the_current_frame_and_later_ones_pad_at_the_tail(ev) -> None:
    assert ev.history_indices(0, 100, 25, 3) == [0] * 25
    assert ev.history_indices(16, 100, 25, 3) == [1, 4, 7, 10, 13] + [13] * 20
    assert ev.history_indices(80, 300, 25, 3) == list(range(5, 78, 3))   # a full history: 25 real frames


@pytest.mark.L0
def test_closed_loop_rounds_condition_on_their_own_frames(ev, tmp_path, videos, monkeypatch) -> None:
    root = make_tree(str(tmp_path / "data"))
    model = run_main(ev, monkeypatch, root, tmp_path / "out", "--num-rollout-rounds", "2",
                     "--num-pred-frames", "8", "--num-history-frames", "9")
    leaf = ev.discover_leaves(root)[0]
    canvas, _, _ = mve.compose_multiview_episode(ev.build_strip_eval(fx.CAMS[0]), leaf)
    offset = FakeModel().offset
    # segment 0: round 0 at frame 0 (GT history), round 1 at frame 8 with frames 0..8 replaced by the prediction
    b0, b1 = model.calls[0][0], model.calls[1][0]
    hist1 = ev.history_indices(8, fx.T_EP, 9, 3)
    assert torch.equal(b0["video"][0][-2], canvas[:, ev.history_indices(0, fx.T_EP, 9, 3)])
    want = (canvas[:, hist1].int() + offset).clamp(0, 255).to(torch.uint8)
    assert torch.equal(b1["video"][0][-2], want)
    assert torch.equal(b1["video"][0][-1][:, 0], (canvas[:, 8].int() + offset).clamp(0, 255).to(torch.uint8))
    assert torch.equal(b1["video"][0][-1][:, 1:], canvas[:, 9:17])


@pytest.mark.L0
def test_history_1_builds_no_history_item(ev, tmp_path, videos, monkeypatch) -> None:
    root = make_tree(str(tmp_path / "data"))
    model = run_main(ev, monkeypatch, root, tmp_path / "out", "--num-history-frames", "1")
    assert all(len(b["video"][0]) == 12 + 1 for b, _ in model.calls)
    assert model.tokenizer_vision_gen.encode_exact_durations == [5, 17]
    assert np.all([b["video"][0][-1].shape[1] == 17 for b, _ in model.calls])
