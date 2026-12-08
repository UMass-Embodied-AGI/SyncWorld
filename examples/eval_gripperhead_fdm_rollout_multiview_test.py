# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""examples/eval_gripperhead_fdm_rollout.py: canvas, caption, metrics, outputs and the server contract.

CPU only: noise videos stand in for the mp4 decoders and a fake model records every batch and "decodes" the
current+future item it was given (shifted by a few grey levels, so the metrics stay finite).
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import prepare_eval_actions as pea  # noqa: E402

from cosmos_framework.data.vfm.action import eval_actions  # noqa: E402
from cosmos_framework.data.vfm.action import multiview_eval as mve  # noqa: E402
from cosmos_framework.data.vfm.action.datasets import gripperhead_fdm_dataset_eval_tiler_test as fx  # noqa: E402
from cosmos_framework.data.vfm.action.datasets.gripperhead_fdm_dataset import GripperheadFDMDataset  # noqa: E402

SCRIPT = Path(__file__).resolve().parent / "eval_gripperhead_fdm_rollout.py"
CAM, OTHER = fx.CAMS[0], fx.CAMS[1]  # evaluated camera / a second camera that must never be shown
CANVAS_HW = (384, 1536)
MULTIVIEW_CAPTION = ("A robot arm interacts with the scene. This video contains concatenated views from multiple "
                     "camera perspectives. The video is 1.0 seconds long and is of 15 FPS. This video is of 384x1536 "
                     "resolution.")


def load_eval_module():
    """The eval script as a module, without init_script()'s process-wide side effects."""
    name = "eval_gripperhead_fdm_rollout"
    if name in sys.modules:
        return sys.modules[name]
    import cosmos_framework.inference.common.init as init

    orig = init.init_script
    init.init_script = lambda *a, **k: None
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        init.init_script = orig


class FakeModel:
    """Records generate_samples_from_batch calls; decodes the current+future item it was given + ``offset``."""

    input_video_key = "video"
    input_caption_key = "ai_caption"

    def __init__(self, offset: int = 3):
        self.config = SimpleNamespace(max_action_dim=32)
        self.vlm_tokenizer = None
        self.vlm_config = SimpleNamespace(use_system_prompt=False)
        self.tokenizer_vision_gen = SimpleNamespace(encode_exact_durations=None,
                                                    model=SimpleNamespace(_encode_exact_durations=set()))
        self.offset = offset
        self.calls = []

    def generate_samples_from_batch(self, batch, **kw):
        self.calls.append((batch, kw))
        return {"vision": [batch[self.input_video_key][0][-1]]}

    def decode(self, latent):
        return ((latent.float() + self.offset).clamp(0, 255) / 255.0 * 2 - 1).unsqueeze(0)


@pytest.fixture(scope="module")
def ev():
    return load_eval_module()


@pytest.fixture
def videos(ev, monkeypatch):
    """Noise videos behind the tiler's reader (the eval reads every camera through the training tiler)."""
    reader = fx.NoiseVideos()
    monkeypatch.setattr(GripperheadFDMDataset, "_read_video", staticmethod(reader))
    monkeypatch.setattr(ev, "tokenize_caption", lambda caption, tok, is_video=False, use_system_prompt=False: [1])
    return reader


def run_main(ev, monkeypatch, root: str, out, *extra: str, model: FakeModel | None = None) -> FakeModel:
    """main() on CPU with a fake model; returns the model (its recorded calls)."""
    model = model or FakeModel()
    monkeypatch.setattr(ev, "load_model", lambda *a, **k: model)
    for k in ("RANK", "WORLD_SIZE"):
        monkeypatch.delenv(k, raising=False)
    argv = ["--checkpoint", "ckpt", "--tag", "t", "--eval-set", root, "--out", str(out), "--no-lpips",
            "--no-side-by-side", "--camera-views", CAM, *extra]
    ev.main(argv, device="cpu")
    return model


def make_tree(root: str, **kw) -> str:
    """The fixture tree with its ``actions.npz`` files; the calibration slots are cut from the poses at interval 1
    (the synthetic clip sweeps each DoF in 4 frames)."""
    fx.make_tree(root, **kw)
    orig = pea.video_frames
    pea.video_frames = lambda d: fx.T_CAL
    try:
        pea.prepare(root, frame_interval=1)
    finally:
        pea.video_frames = orig
    return root


def read_csv(path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


# ================================================================== defaults + geometry
@pytest.mark.L0
def test_default_flags_are_the_reference_protocol(ev) -> None:
    a = ev.build_arg_parser().parse_args(["--checkpoint", "c", "--eval-set", "e", "--tag", "t"])
    assert (a.num_history_frames, a.history_frame_stride, a.num_pred_frames, a.fps) == (25, 3, 16, 15.0)
    assert (a.use_calibration, a.calib_null, a.calib_segments, a.calib_seg_len) == (True, False, 12, 5)
    assert (a.num_steps, a.action_cfg_scale, a.action_null_scope, a.shift) == (35, 5.0, "last", 5.0)
    assert (a.num_rollout_rounds, a.compile_model, a.side_by_side) == (1, False, True)
    assert (a.multiview_cell_size, a.multiview_cell_aspect) == (512, "4x3")


@pytest.mark.L0
def test_strip_eval_shows_only_the_camera_in_tp0(ev) -> None:
    mv = ev.build_strip_eval("side_rgb")
    assert mv.tier == "mv_strip3_512_4x3" and mv.canvas_wh == (1536, 384)
    assert mv.rects == ((0, 0, 512, 384), (512, 0, 512, 384), (1024, 0, 512, 384))
    assert mv.drop_roles == ("tp1", "wrist") and mv.tp0_camera == "side_rgb"


@pytest.mark.L0
def test_caption_is_the_training_multiview_caption(ev) -> None:
    assert ev.eval_caption(16, 15.0, *CANVAS_HW) == MULTIVIEW_CAPTION


@pytest.mark.L0
@pytest.mark.parametrize(
    "src_hw,slot,region",
    [((512, 512), (0, 0, 512, 384), (0, 0, 512, 384)),         # square source: the 4:3 band at the anchor
     ((384, 512), (512, 0, 512, 384), (576, 48, 960, 336)),    # 4:3 source: what a square cell would show too
     ((360, 640), (0, 0, 512, 384), (64, 48, 448, 336))],      # 16:9 source: the 4:3 band of its centre square
)
def test_fov_region_geometry(ev, src_hw, slot, region) -> None:
    assert ev.fov_region(src_hw, slot, 0.5) == region


@pytest.mark.L0
def test_episode_canvas_is_the_training_canvas_and_round_trips(ev, tmp_path, videos) -> None:
    root = make_tree(str(tmp_path / "data"))
    leaf = ev.discover_leaves(root)[0]
    mv = ev.build_strip_eval(CAM)
    frames, actions, plan, src_hw = ev.read_episode(leaf, mv, "cpu")
    want, _, _ = mve.compose_multiview_episode(mv, leaf)
    assert frames.shape == (fx.T_EP, 3, *CANVAS_HW) and set(src_hw) == {"tp0"}
    assert torch.equal(ev._to_u8(frames.permute(1, 0, 2, 3)), want)
    assert int(want[:, :, :, 512:].max()) == 0          # tp1 and wrist cells are black
    assert len(actions) == fx.T_EP and actions.source == "pseudo_command" and actions.calib_frames is None


@pytest.mark.L0
def test_segment_metrics_score_the_tp0_cell_not_the_canvas(ev) -> None:
    rng = np.random.default_rng(0)
    gt = np.zeros((3, *CANVAS_HW, 3), dtype=np.uint8)
    gt[:, :, :512] = rng.integers(0, 256, size=(3, 384, 512, 3))
    pred = gt.copy()
    pred[:, :, :512] = np.clip(gt[:, :, :512].astype(int) + 4, 0, 255)
    m = ev.segment_metrics(pred, gt, (0, 0, 512, 384), ev.fov_region((384, 512), (0, 0, 512, 384)), None, "cpu")
    cell_psnr = np.mean([ev._rw_psnr(pred[i, :, :512], gt[i, :, :512]) for i in range(3)])
    assert m["num_frames_eval"] == 3 and m["psnr"] == pytest.approx(cell_psnr)
    assert m["psnr"] < ev._rw_psnr(pred[0], gt[0])     # the whole canvas (black cells) would score higher
    assert np.isfinite(m["psnr_fov"]) and np.isnan(m["lpips"]) and np.isnan(m["lpips_fov"])


# ================================================================== end to end (main on CPU)


@pytest.mark.L0
def test_main_feeds_the_reference_conditioning_and_writes_the_outputs(ev, tmp_path, videos, monkeypatch) -> None:
    root = make_tree(str(tmp_path / "data"))
    model = run_main(ev, monkeypatch, root, tmp_path / "out")
    leaf = ev.discover_leaves(root)[0]
    mv = ev.build_strip_eval(CAM)
    canvas, plan, _ = mve.compose_multiview_episode(mv, leaf)
    actions = eval_actions.read(leaf)
    assert [kw for _, kw in model.calls] == [dict(guidance=1.0, action_guidance=5.0, seed=[0], num_steps=35,
                                                  shift=5.0, action_null_scope="last")] * 3
    assert model.tokenizer_vision_gen.encode_exact_durations == [5, 17, 25]
    calib_dir = os.path.join(os.path.dirname(leaf), "calibration")
    calib_main, _ = mve.load_multiview_dir(mv, calib_dir, plan)
    for (batch, _), start in zip(model.calls, (0, 16, 32)):
        vids, acts = batch["video"][0], batch["action"][0]
        assert len(vids) == 12 + 2 and batch["ai_caption"] == [MULTIVIEW_CAPTION]
        assert [tuple(v.shape) for v in vids] == [(3, 5, *CANVAS_HW)] * 12 + [(3, 25, *CANVAS_HW), (3, 17, *CANVAS_HW)]
        assert all(int(v[:, :, :, 512:].max()) == 0 for v in vids)   # only the tp0 cell is shown, everywhere
        hist = ev.history_indices(start, fx.T_EP, 25, 3)
        cf = [min(start + j, fx.T_EP - 1) for j in range(17)]
        assert torch.equal(vids[12], canvas[:, hist]) and torch.equal(vids[13], canvas[:, cf])
        assert torch.equal(acts[12][:, :7], torch.from_numpy(actions.item(hist)))
        assert torch.equal(acts[13][:, :7], torch.from_numpy(actions.item(cf)))
        assert all(a.shape == (4, 32) and float(a[:, 7:].abs().sum()) == 0 for a in acts[:12])
        first = vids[0]
        assert any(torch.equal(first, mve.tile_multiview(mv, calib_dir, plan, calib_main, list(range(s, s + 5))))
                   for s in range(len(calib_main) - 4)) or int(first.max()) > 0
    view_dir = tmp_path / "out" / "t" / CAM
    rows = read_csv(view_dir / "metrics_full_episode.csv")
    assert list(rows[0]) == ev._SCHEMA and [r["episode"] for r in rows] == ["episode_0000"] * 3 + ["average"]
    assert {r["action_source"] for r in rows[:3]} == {"pseudo_command"}
    summary = json.loads((view_dir / "summary.json").read_text())
    assert summary["n_segments"] == 3 and summary["action_sources"] == {"pseudo_command": 1}
    assert summary["calib_sources"] == {"pseudo_command": 1}
    assert set(summary["metric_columns"]) >= set(ev.METRIC_COLUMNS)
    s = summary["settings"]
    assert (s["camera_view"], s["caption"], s["action_null_scope"], s["calib_segments"]) == (
        CAM, MULTIVIEW_CAPTION, "last", 12)
    assert summary["average_metrics"]["psnr"] > 30   # the fake prediction is the GT + 3 grey levels


@pytest.mark.L0
def test_calib_null_keeps_twelve_zeroed_slots(ev, tmp_path, videos, monkeypatch) -> None:
    root = make_tree(str(tmp_path / "data"))
    model = run_main(ev, monkeypatch, root, tmp_path / "out", "--calib-null")
    for batch, _ in model.calls:
        vids, acts = batch["video"][0], batch["action"][0]
        assert len(vids) == 14 and all(int(v.max()) == 0 and v.shape == (3, 5, *CANVAS_HW) for v in vids[:12])
        assert all(float(a.abs().sum()) == 0 and a.shape[0] == 4 for a in acts[:12])
        assert int(vids[13].max()) > 0


@pytest.mark.L0
def test_missing_calibration_is_skipped_unless_calib_null(ev, tmp_path, videos, monkeypatch) -> None:
    root = make_tree(str(tmp_path / "data"), calib_cams=(OTHER,))   # the clip lacks the evaluated camera
    with pytest.raises(SystemExit):
        run_main(ev, monkeypatch, root, tmp_path / "a")
    summary_dir = tmp_path / "a" / "t" / CAM
    assert json.loads((summary_dir / "_skipped_rank0.json").read_text())
    model = run_main(ev, monkeypatch, root, tmp_path / "b", "--calib-null")
    assert len(model.calls) == 3
    summary = json.loads((tmp_path / "b" / "t" / CAM / "summary.json").read_text())
    assert summary["calib_sources"] == {"null": 1}


@pytest.mark.L0
def test_resume_skips_done_episodes_and_refuses_other_settings(ev, tmp_path, videos, monkeypatch) -> None:
    root = make_tree(str(tmp_path / "data"), n_eps=2)
    assert len(run_main(ev, monkeypatch, root, tmp_path / "out", "--max-episodes", "1").calls) == 3
    assert len(run_main(ev, monkeypatch, root, tmp_path / "out").calls) == 3   # only episode 1
    summary = json.loads((tmp_path / "out" / "t" / CAM / "summary.json").read_text())
    assert summary["n_episodes"] == 2 and summary["n_segments"] == 6
    with pytest.raises(SystemExit, match="other settings"):
        run_main(ev, monkeypatch, root, tmp_path / "out", "--num-steps", "20")


@pytest.mark.L0
def test_episode_list_selects_and_orders_the_episodes(ev, tmp_path, videos, monkeypatch) -> None:
    root = make_tree(str(tmp_path / "data"), n_eps=3)
    leaves = ev.discover_leaves(root)
    lst = tmp_path / "list.json"
    lst.write_text(json.dumps([os.path.relpath(leaves[2], root), {"path": leaves[0]}]))
    assert ev.read_episode_list(str(lst), root) == [leaves[2], leaves[0]]
    model = run_main(ev, monkeypatch, root, tmp_path / "out", "--episode-list", str(lst),
                     "--num-rollout-rounds", "1")
    assert len(model.calls) == 6


@pytest.mark.L0
def test_discovery_accepts_the_requested_camera_names(ev, tmp_path, videos, monkeypatch) -> None:
    root = make_tree(str(tmp_path / "data"), cams=("front_camera",), calib_cams=("front_camera",))
    assert ev.discover_leaves(root) == []                            # auto-detection needs rgb / *_rgb names
    assert len(ev.discover_leaves(root, views=("front_camera",))) == 1
    model = run_main(ev, monkeypatch, root, tmp_path / "out", "--camera-views", "front_camera")
    assert len(model.calls) == 3


@pytest.mark.L0
def test_resume_only_reuses_results_of_the_same_episode(ev, tmp_path, videos, monkeypatch) -> None:
    root = make_tree(str(tmp_path / "data"), n_eps=2)
    leaves = ev.discover_leaves(root)
    for k, leaf in enumerate(leaves):
        lst = tmp_path / f"list{k}.json"
        lst.write_text(json.dumps([leaf]))
        model = run_main(ev, monkeypatch, root, tmp_path / "out", "--episode-list", str(lst))
        assert len(model.calls) == 3                                  # episode_0000 is another leaf each time
        rows = read_csv(tmp_path / "out" / "t" / CAM / "metrics_full_episode.csv")
        assert {r["leaf"] for r in rows[:-1]} == {os.path.realpath(leaf)}
    assert len(run_main(ev, monkeypatch, root, tmp_path / "out", "--episode-list", str(lst)).calls) == 0


@pytest.mark.L0
def test_calib_null_does_not_read_the_calibration_clip(ev, tmp_path, videos, monkeypatch) -> None:
    root = make_tree(str(tmp_path / "data"))
    calib_actions = Path(ev.discover_leaves(root)[0]).parent / "calibration" / eval_actions.FILE_NAME
    calib_actions.write_bytes(b"not an npz")                          # an unreadable clip
    with pytest.raises(SystemExit):
        run_main(ev, monkeypatch, root, tmp_path / "a")
    model = run_main(ev, monkeypatch, root, tmp_path / "b", "--calib-null")
    assert len(model.calls) == 3
    summary = json.loads((tmp_path / "b" / "t" / CAM / "summary.json").read_text())
    assert summary["calib_sources"] == {"null": 1}


@pytest.mark.L0
def test_a_set_without_actions_files_points_to_the_converter(ev, tmp_path, videos, monkeypatch) -> None:
    root = fx.make_tree(str(tmp_path / "data"))                       # pose.pkl only, no actions.npz
    assert ev.discover_leaves(root) == []
    with pytest.raises(SystemExit, match="prepare_eval_actions.py"):
        run_main(ev, monkeypatch, root, tmp_path / "out")


@pytest.mark.L0
def test_the_episode_is_cut_to_the_shorter_of_video_and_actions(ev, tmp_path, videos) -> None:
    root = make_tree(str(tmp_path / "data"))
    leaf = ev.discover_leaves(root)[0]
    mv = ev.build_strip_eval(CAM)
    full = eval_actions.read(leaf)
    eval_actions.write(leaf, full.action[:30], full.source)                # fewer action rows than video frames
    frames, actions, _, _ = ev.read_episode(leaf, mv, "cpu")
    assert frames.shape[0] == 30 and len(actions) == 30
    eval_actions.write(leaf, full.action, full.source)
    videos.length_by_cam[CAM] = 25                                         # fewer video frames than action rows
    frames, actions, _, _ = ev.read_episode(leaf, mv, "cpu")
    assert frames.shape[0] == 25 and len(actions) == fx.T_EP


@pytest.mark.L0
def test_a_camera_no_episode_has_is_reported_as_such(ev, tmp_path, videos, monkeypatch) -> None:
    root = make_tree(str(tmp_path / "data"))
    with pytest.raises(SystemExit, match=r"check --camera-views") as exc:
        run_main(ev, monkeypatch, root, tmp_path / "out", "--camera-views", "side_rgb")
    assert CAM in str(exc.value)
