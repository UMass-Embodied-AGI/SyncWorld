#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Full-episode video evaluation of the gripperhead forward-dynamics model.

Each eval episode is rolled out from its first to its last frame, ``--num-pred-frames`` (16) at a time, and
every prediction is scored against the ground truth. With the default flags this is the evaluation protocol of
the released checkpoint; a checkpoint trained with the default recipe needs no other flag.

INPUT CANVAS: the multi-camera strip the model was trained on -- three 512x384 cells ``tp0 | tp1 | wrist`` on a
1536x384 canvas, built by the training tiler (``cosmos_framework.data.vfm.action.multiview_eval``). The camera
given by ``--camera-views`` is shown in the ``tp0`` cell; ``tp1`` and ``wrist`` are black (the training view
dropout case). The episode's calibration clip is tiled the same way, from the same camera.

CONDITIONING (mirrors the training sample ``[calib x K] + [history] + [current+future]``):
  - ``--calib-segments`` (12) calibration items of ``--calib-seg-len`` (5) frames: the slots listed in the
    calibration clip's ``actions.npz``;
  - a history item of ``--num-history-frames`` (25) frames every ``--history-frame-stride`` (3) frames before the
    current frame, padded like training (the last real frame repeated when the episode start is closer);
  - the current+future item: the current frame + ``--num-pred-frames`` future frames to generate.
  Every action block is a command action ``[dx, dy, dz cm, roll, pitch, yaw deg, gripper_open]`` aggregated from
  the per-frame commands in the leaf's ``actions.npz`` (``cosmos_framework.data.vfm.action.eval_actions``), exactly
  as the training dataset aggregates them. ``examples/prepare_eval_actions.py`` writes these files for a set of
  your own. ``--calib-null`` keeps the calibration slots but zeroes them (the history-only setting).

ROLLOUT: segment ``s`` starts at frame ``16 s``. With ``--num-rollout-rounds 1`` (default) every segment is
predicted from ground-truth history (teacher forcing). With N > 1 rounds, each later round feeds the model's
own frames back as history and the rounds are stitched into one segment (closed-loop error accumulation).

METRICS: PSNR / SSIM / LPIPS of the ``tp0`` cell at its native 512x384 resolution (never the whole canvas,
whose black cells would inflate the scores), per frame and averaged over the segment's 17 frames (the
conditioning frame included). ``psnr_fov`` / ``ssim_fov`` / ``lpips_fov`` score the camera's 4:3 common field
of view resized to 256x192, a resolution-normalized variant.

OUTPUT: ``<out>/<tag>/<view>/``
  - ``episode_{k:04d}/seg{s:04d}_start{frame:06d}.mp4``: ``[GT | prediction]`` of the tp0 cell;
  - ``metrics_full_episode.csv``: one row per segment + a final ``average`` row (segment-weighted);
  - ``summary.json``: the averages, the column meanings and the full evaluation settings;
  and ``<out>/<tag>/summary_by_view.json``.

    PYTHONPATH=. torchrun --nproc_per_node=1 examples/eval_gripperhead_fdm_rollout.py \\
        --checkpoint ./SyncWorld-ckpt --eval-set <dir of episode leaves> --camera-views side_rgb --tag libero

``--nproc_per_node N`` evaluates N episode shards in parallel, one GPU each.
"""

from cosmos_framework.inference.common.init import init_script

init_script()

# Data-parallel eval shards EPISODES across ranks (each rank runs the full model on its own episodes), not model
# weights. init_script() already selected this rank's CUDA device; tear the process group down so the model builds
# exactly like a single-GPU eval (parallel_dims=None: no FSDP sharding, no cross-rank CFG all-reduce). Otherwise a
# rank that finishes its shard early stops issuing collectives and the other ranks deadlock. Ranks coordinate only
# through files in the output directory.
import uuid

import torch.distributed as _dist

# Identifies this launch in the ranks' done markers, so markers left by an earlier run are never mistaken for ours.
_RUN_TOKEN = uuid.uuid4().hex
if _dist.is_initialized():
    if _dist.get_world_size() > 1:
        _token = [_RUN_TOKEN]
        _dist.broadcast_object_list(_token, src=0)
        _RUN_TOKEN = str(_token[0])
    _dist.destroy_process_group()

import argparse
import csv
import json
import math
import os
import time as _time
import zipfile
from pathlib import Path

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.data.vfm.action import eval_actions
from cosmos_framework.data.vfm.action import multiview_eval as mve
from cosmos_framework.data.vfm.action.datasets.gripperhead_fdm_dataset import (
    NEUTRAL_CAPTION_SEED,
    build_padded_sparse_history_indices,
)
from cosmos_framework.data.vfm.action.domain_utils import get_domain_id
from cosmos_framework.data.vfm.action.transforms import (
    augment_action_caption_for_inference,
    build_sequence_plan_from_mode,
)
from cosmos_framework.inference.model import Cosmos3OmniConfig, Cosmos3OmniModel
from cosmos_framework.model.vfm.vlm.qwen3_vl.utils import tokenize_caption

_RGB = ("agentview_rgb", "front_rgb", "base_camera_rgb", "render_camera_rgb", "left_rgb", "side_rgb", "rgb")
# Wrist / in-hand views: excluded from the auto-detected camera set (still selectable explicitly).
_WRIST = ("wrist_rgb", "eye_in_hand_rgb", "hand_rgb", "robot0_eye_in_hand_rgb", "wrist", "eye_in_hand", "hand")

TP0 = "tp0"
FOV_WH = (256, 192)  # (W, H) of the common-field-of-view metric crop
_FOV_CELL_ASPECTS = ((1, 1), (4, 3))  # the cell aspects the tiler supports
_FOV_ASPECT = (4, 3)
ACTION_NULL_SCOPES = ("all", "last")


def _is_rgb_view(name: str) -> bool:
    """A camera dir name that looks like an RGB camera (``rgb`` or ``*_rgb``)."""
    return name == "rgb" or name.endswith("_rgb")


def _list_views(leaf: str, non_wrist_only: bool = True) -> list[str]:
    """RGB camera subdirs (each holding ``video.mp4``) directly under ``leaf``; wrist views dropped when
    ``non_wrist_only``. Ordered by the ``_RGB`` priority list, then alphabetically."""
    if not os.path.isdir(leaf):
        return []
    out = []
    for name in os.listdir(leaf):
        if not (_is_rgb_view(name) and os.path.isfile(os.path.join(leaf, name, "video.mp4"))):
            continue
        if non_wrist_only and name in _WRIST:
            continue
        out.append(name)
    pri = {v: i for i, v in enumerate(_RGB)}
    return sorted(out, key=lambda v: (pri.get(v, 999), v))


def discover_leaves(root: str, calib_dirname: str = "calibration", views: tuple[str, ...] = ()) -> list[str]:
    """Episode leaves under ``root`` (recursive): dirs with ``actions.npz`` and a camera subdir holding ``video.mp4`` --
    one of ``views`` when given, else any RGB camera (``rgb`` or ``*_rgb``). Handles both a flat ``ep_*/`` layout and
    the nested ``<task>/<episode_N>/<camera_poses_M>/{expert,...}/`` tree. Calibration dirs are conditioning clips,
    not prediction targets, and are skipped. Sorted (deterministic order)."""
    leaves = []
    for dirpath, dirnames, filenames in os.walk(root):
        if os.path.basename(dirpath) == calib_dirname:
            dirnames[:] = []
            continue
        if eval_actions.FILE_NAME not in filenames:
            continue
        if views:
            has_camera = any(os.path.isfile(os.path.join(dirpath, v, "video.mp4")) for v in views)
        else:
            has_camera = bool(_list_views(dirpath, non_wrist_only=False))
        if has_camera:
            leaves.append(dirpath)
    return sorted(leaves)


def read_episode_list(path: str, eval_set: str = "") -> list[str]:
    """Leaves listed in ``path``: a JSON list (of paths or ``{"path": ...}`` objects) or a text file with one path
    per line. Relative paths resolve against ``eval_set``."""
    text = Path(path).read_text()
    try:
        entries = json.loads(text)
    except ValueError:
        entries = [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    leaves = []
    for e in entries:
        p = str(e["path"] if isinstance(e, dict) else e)
        if eval_set and not os.path.isabs(p):
            p = os.path.join(eval_set, p)
        leaves.append(p)
    return leaves


# ------------------------------------------------------------------ model loading
def _config_from_dir(d: Path, vae_path: str = "") -> Cosmos3OmniConfig:
    cfg = d / "config.json" if (d / "config.json").exists() else d / "model" / "config.json"
    if not cfg.exists():
        raise FileNotFoundError(f"no config.json under {d}")
    model_cfg = json.loads(cfg.read_text())["model"]
    # VAE: force LOCAL loading from an absolute Wan2.2_VAE.pth when given. The base config ships
    # vae_path="pretrained/..." + bucket_name="bucket" => s3://bucket/..., which needs object-store
    # credentials; clearing bucket_name and pointing vae_path at the local file makes the eval
    # self-contained (same Wan2.2 VAE weights either way).
    wan = (vae_path or "").strip()
    if wan:
        def _override_vae(o):
            if isinstance(o, dict):
                if "vae_path" in o:            # the VIDEO tokenizer dict ("avae_path" is a different key)
                    o["vae_path"] = wan
                    o["bucket_name"] = ""
                for v in o.values():
                    _override_vae(v)
            elif isinstance(o, list):
                for v in o:
                    _override_vae(v)
        _override_vae(model_cfg)
        print(f"[eval] --vae-path override -> vae_path={wan} (bucket_name cleared)", flush=True)
    # Sound is DISABLED in gripperhead FDM training ({"override /sound_tokenizer": None} in the experiment
    # config), so the checkpoint has no sound expert and FDM eval is vision+action only. The base
    # config.json keeps sound_gen=True + a sound_tokenizer, which makes the model build fetch the audio
    # tokenizer (nvidia/Cosmos3-Nano/sound_tokenizer), impossible without network. Disable it to match
    # how the checkpoint was trained (the sound branch is unused by FDM generation either way).
    try:
        if isinstance(model_cfg.get("config"), dict):
            model_cfg["config"]["sound_gen"] = False
            model_cfg["config"]["sound_tokenizer"] = None
            print("[eval] sound disabled (sound_gen=False, sound_tokenizer=None)", flush=True)
    except (KeyError, TypeError) as e:
        print(f"[eval] WARN: could not disable sound ({e!r})", flush=True)
    return Cosmos3OmniConfig(model=model_cfg)


def _patch_offline_vlm_processor(qwen_assets: str = ""):
    """Serve the VLM processor from a local dir so the eval can run offline.

    The VLM processor config (build_processor_lazy repository=nvidia/Cosmos3-Nano) otherwise runs
    `uvx hf@X download nvidia/Cosmos3-Nano`, which needs pypi + HuggingFace network. When
    ``qwen_assets`` points at a local qwen3vl_assets dir, monkeypatch the single download choke point
    (checkpoint_db._hf_download) to return that dir for the Cosmos3-Nano repo; build_processor then
    from_pretrained's the local files. No-op when unset (normal online download)."""
    qwen = (qwen_assets or "").strip()
    if not (qwen and os.path.isdir(qwen)):
        return
    import cosmos_framework.utils.checkpoint_db as _ckdb
    _orig = _ckdb._hf_download

    def _patched(cmd_args):
        repo = str(cmd_args[0]) if cmd_args else ""
        if "Cosmos3-Nano" in repo:
            print(f"[eval] offline VLM processor: _hf_download({repo}) -> local {qwen}", flush=True)
            return qwen
        return _orig(cmd_args)

    _ckdb._hf_download = _patched
    print(f"[eval] --qwen-assets -> patched _hf_download to serve Cosmos3-Nano from {qwen}", flush=True)


def _load_dcp_partial(weights: Path, config: Cosmos3OmniConfig, compile_enabled: bool = False):
    """Load a raw training DCP that saved only the trainable MoT (not the frozen Qwen ViT), which is
    absent from the checkpoint. FDM generation conditions on VAE latents + action + text and does not
    invoke the ViT, so a PARTIAL load (skip missing keys, leave ViT at init) is correct and avoids the
    heavyweight export_model consolidation."""
    import attrs
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
    from torch.distributed.checkpoint.state_dict import get_model_state_dict

    from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig

    config.parallelism = attrs.asdict(ParallelismConfig())
    config.compile = attrs.asdict(CompileConfig(enabled=compile_enabled))
    model = Cosmos3OmniModel(config)
    sd = get_model_state_dict(model.model)
    # no_dist=True: single-process load; this module tears the process group down at import (see the top).
    dcp.load(state_dict=sd, storage_reader=FileSystemReader(str(weights)),
             planner=DefaultLoadPlanner(allow_partial_load=True), no_dist=True)
    return model


def load_model(checkpoint: str, base_config_dir: str | None, vae_path: str = "",
               qwen_assets: str = "", compile_enabled: bool = False):
    """Build the model and load ``checkpoint``, in eval mode.

    An exported checkpoint (``config.json`` + full weights, e.g. the released one) is loaded strictly and
    ``base_config_dir`` may be None. A raw training DCP iteration dir stores no config: ``base_config_dir`` must hold
    the base model's ``config.json`` and the weights are loaded partially (the frozen ViT is not saved).
    ``vae_path`` / ``qwen_assets`` make the build offline (see ``--vae-path`` / ``--qwen-assets``)."""
    _patch_offline_vlm_processor(qwen_assets)   # no-op unless --qwen-assets points at a local dir
    ckpt = Path(checkpoint)
    has_cfg = (ckpt / "config.json").exists() or (ckpt / "model" / "config.json").exists()
    if has_cfg:  # an exported/consolidated dir (config.json + full weights incl ViT) -> strict load
        wrapper = Cosmos3OmniModel.from_pretrained_dcp(
            ckpt, config=_config_from_dir(ckpt, vae_path), compile_config=CompileConfig(enabled=compile_enabled))
        m = wrapper.model
    else:  # a raw training DCP iter dir -> partial load (frozen ViT not in the checkpoint)
        if not base_config_dir:
            raise FileNotFoundError(f"{checkpoint} has no config.json; pass --base-config-dir")
        config = _config_from_dir(Path(base_config_dir), vae_path)
        weights = ckpt / "model" if (ckpt / "model").exists() else ckpt
        m = _load_dcp_partial(Path(weights), config, compile_enabled).model
    # Data-parallel eval: ranks sample DIFFERENT episodes, so they issue different numbers of sampler steps. The
    # model's per-step cross-rank collectives (CFG all-reduce, seed broadcasts) assume lockstep ranks and would hang
    # once the fastest rank finishes. The weights are loaded replicated, so every rank is self-contained: clear
    # parallel_dims to put every collective on its local no-op branch.
    if getattr(m, "parallel_dims", None) is not None:
        m.parallel_dims = None
    m.eval()
    return m



# ------------------------------------------------------------------ episode reading
def _read_video(path: str) -> np.ndarray:
    import imageio.v3 as iio
    try:
        return iio.imread(path, plugin="pyav")  # (T,H,W,C) uint8
    except Exception:
        return iio.imread(path)


def build_strip_eval(camera: str, *, cell_size: int = 512, cell_aspect: str = "4x3",
                     calib_dirname: str = "calibration") -> mve.MultiviewEval:
    """The training strip tiler showing ``camera`` as ``tp0`` and every other role black (dropped)."""
    canonical = mve.build_multiview_eval(layout="strip", cell_size=cell_size, cell_aspect=cell_aspect,
                                         calib_dirname=calib_dirname)
    others = tuple(r for r in canonical.expected_roles if r != TP0)
    return mve.build_multiview_eval(layout="strip", cell_size=cell_size, cell_aspect=cell_aspect,
                                    calib_dirname=calib_dirname, drop_roles=others, tp0_camera=camera)


def read_episode(leaf: str, mv: mve.MultiviewEval, device: str):
    """The episode as the training canvas and its actions: ``(frames (T, 3, H, W) in [-1, 1], actions, plan, {role:
    source (H, W)})``, T the shorter of the video and the ``actions.npz`` rows. The whole episode is tiled once;
    composition is per frame, so every window sliced from it equals the item the training dataset builds, and
    ``_to_u8`` maps it back to the exact training uint8 canvas."""
    actions = eval_actions.read(leaf)
    canvas, plan, src_hw = mve.compose_multiview_episode(mv, leaf)              # (C,T,H,W) uint8
    n = min(canvas.shape[1], len(actions))
    v = canvas.to(device).permute(1, 0, 2, 3).float().div_(255.0).mul_(2).sub_(1)
    return v[:n], actions, plan, src_hw


def eval_caption(num_pred_frames: int, fps: float, height: int, width: int) -> str:
    """The training caption of a multi-camera sample: the neutral prompt + the viewpoint, duration / FPS and
    resolution sentences of the current+future item (``num_pred_frames + 1`` frames of ``height x width``)."""
    return augment_action_caption_for_inference(NEUTRAL_CAPTION_SEED, viewpoint="concat_view",
                                                num_frames=int(num_pred_frames) + 1, fps=float(fps),
                                                height=int(height), width=int(width))


def history_indices(start: int, total: int, num_history_frames: int, stride: int) -> list[int]:
    """Frame indices of the history item of the window whose current frame is ``start``: the training eval-mode
    history -- the ``min(H, start // stride)`` most recent sparse frames, then the last of them repeated (the current
    frame repeated at the episode start)."""
    T, H, S = int(total), int(num_history_frames), max(1, int(stride))

    def clamp(x: int) -> int:
        return max(0, min(int(x), T - 1))

    anchor = clamp(start)
    idx = build_padded_sparse_history_indices(anchor=anchor, num_history_frames=H, history_frame_stride=S,
                                              num_real_frames=min(H, anchor // S))
    return [clamp(i) for i in idx]


# ------------------------------------------------------------------ batch
def _to_u8(x: torch.Tensor) -> torch.Tensor:
    """(C,T,H,W) in [-1,1] -> (C,T,H,W) uint8 [0,255] (the multi-item VAE path expects uint8 items)."""
    return ((x.clamp(-1, 1) + 1) / 2 * 255.0).round().clamp(0, 255).to(torch.uint8)


def build_fdm_batch_multiitem(model, video_u8_list, action_list, caption, device, fps=15.0,
                              mode: str = "forward_dynamics"):
    """N-item FDM batch matching training's multi-item ``[calib x K] + [history] + [current+future]`` sample.

    Every item except the last is fully conditioning; the last (current+future) item conditions on its current-frame
    latent and generates the future. Video items are uint8 (C,T,H,W) without ``is_preprocessed``: the multi-item
    intake normalizes them to [-1,1] for the VAE. ONE sequence plan is built from the last item (one conditioning
    latent); the packer marks every other item fully conditioning and anchors each action block to its own item's
    temporal offset (``share_vision_temporal_positions=False``), as ``ActionTransformPipeline._call_multiitem`` does."""
    maxD = model.config.max_action_dim

    def pad(a):
        p = torch.zeros(a.shape[0], maxD, device=device)
        p[:, : a.shape[1]] = a.to(device)
        return p

    vids = [v.to(device) for v in video_u8_list]
    acts = [pad(a) for a in action_list]
    dims = [torch.tensor(int(a.shape[1]), dtype=torch.long, device=device) for a in action_list]
    sizes = [torch.tensor([[v.shape[-2], v.shape[-1], v.shape[-2], v.shape[-1]]],
                          dtype=torch.float32, device=device) for v in vids]
    cf = vids[-1]
    sp = build_sequence_plan_from_mode(mode, video_length=cf.shape[1],
                                       action_length=action_list[-1].shape[0], has_text=True,
                                       num_condition_latent_frames=1)
    sp.share_vision_temporal_positions = False   # distinct time states per item, as in the training transform
    ids = tokenize_caption(caption, model.vlm_tokenizer, is_video=False,
                           use_system_prompt=model.vlm_config.use_system_prompt)
    return {
        model.input_video_key:   [vids],   # per-sample list of N items
        "action":                [acts],    # per-sample list of N blocks
        "raw_action_dim":        [dims],    # per-sample list of N scalars
        "image_size":            [sizes],   # per-sample list of N image sizes
        "mode":                  [mode],
        model.input_caption_key: [caption],
        "text_token_ids":        [torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)],
        # conditioning_fps drives the model's fps modulation and must match training (15).
        "fps":                   torch.tensor([float(fps)], device=device),
        "conditioning_fps":      torch.tensor([float(fps)], device=device),
        "domain_id":             [torch.tensor(get_domain_id("gripperhead"), dtype=torch.long, device=device)],
        "sequence_plan":         [sp],
    }


# ------------------------------------------------------------------ calibration items (as the training dataset)
def resolve_calib_dir(leaf: str, calib_dirname: str = "calibration", view: str = "rgb") -> str | None:
    """The episode's calibration clip for camera ``view``: ``<leaf>/<calib_dirname>``, else the leaf's sibling
    ``../<calib_dirname>`` (the ``<camera_poses_M>/{expert, calibration}`` layout); None when neither has the camera
    and an ``actions.npz``."""
    for c in (os.path.join(leaf, calib_dirname), os.path.join(os.path.dirname(leaf.rstrip("/")), calib_dirname)):
        if (os.path.isdir(c) and os.path.isfile(os.path.join(c, view, "video.mp4"))
                and os.path.isfile(os.path.join(c, eval_actions.FILE_NAME))):
            return c
    return None


_ROT_DIMS = {"rot6d": 6, "euler_xyz": 3, "quat_xyzw": 4, "axisangle": 3, "rot9d": 9}


def build_null_calib_items(args, device, ep_frames):
    """The K NULL calibration items: the training dataset's calibration-dropped case (the K slots kept, black uint8
    video ``(C, calib_seg_len, h, w)`` + an all-zero ``(calib_seg_len - 1, D)`` action block each).

    ``args`` needs ``calib_seg_len``, ``calib_segments`` and ``action_rot_format``; ``ep_frames`` is the episode's
    ``(T, C, h, w)`` canvas (only its shape is read)."""
    C, h, w = int(ep_frames.shape[1]), int(ep_frames.shape[2]), int(ep_frames.shape[3])
    L = int(args.calib_seg_len)
    D = 3 + _ROT_DIMS.get(getattr(args, "action_rot_format", "euler_xyz"), 6) + 1
    vids = [torch.zeros((C, L, h, w), dtype=torch.uint8, device=device) for _ in range(int(args.calib_segments))]
    acts = [torch.zeros((max(1, L) - 1, D), dtype=torch.float32) for _ in range(int(args.calib_segments))]
    return vids, acts


def build_calib_eval_items(calib_dir: str, args, device, mv: mve.MultiviewEval, plan: dict):
    """The calibration clip as K (uint8 video item, command action block) pairs, like the training dataset's
    calibration items. Returns ``(vids, acts, source)``.

    Slot k shows the frames ``calib_frames[k]`` of the clip's ``actions.npz`` with their aggregated actions; the
    slots must be ``(calib_segments, calib_seg_len)``. The video items are tiled with the EPISODE's plan, as in
    training. ``args.calib_null`` zeroes the content and keeps the slots (the calibration-dropped case)."""
    actions = eval_actions.read(calib_dir)
    slots = actions.calib_frames
    want = (int(args.calib_segments), int(args.calib_seg_len))
    if slots is None or tuple(slots.shape) != want:
        raise ValueError(f"{calib_dir}: {eval_actions.FILE_NAME} lists calibration slots of shape "
                         f"{None if slots is None else tuple(slots.shape)}, the model takes {want}. The published "
                         "sets carry 12 x 5 slots; for other settings rewrite the files from the source poses with "
                         "examples/prepare_eval_actions.py --overwrite --calib-segments K --calib-seg-len L.")
    calib_main, _ = mve.load_multiview_dir(mv, calib_dir, plan)
    try:
        if int(slots.max()) >= len(calib_main):
            raise ValueError(f"{calib_dir}: calibration slot frame {int(slots.max())} beyond its "
                             f"{len(calib_main)}-frame video")
        vids, acts = [], []
        for frames in slots.tolist():
            vids.append(mve.tile_multiview(mv, calib_dir, plan, calib_main, frames).to(device))
            acts.append(torch.from_numpy(actions.item(frames)))
    finally:
        mve.release_multiview(mv)
    if getattr(args, "calib_null", False):
        vids = [torch.zeros_like(x) for x in vids]
        acts = [torch.zeros_like(a) for a in acts]
    return vids, acts, actions.source


# ------------------------------------------------------------------ metrics
# PSNR on the uint8 MSE; SSIM with a Gaussian window (11, sigma 1.5), C1 = 0.01^2, C2 = 0.03^2; LPIPS = AlexNet on
# [-1, 1]. All per frame, then the mean over the segment.
def _to_tensor_01(img_u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1).unsqueeze(0).float() / 255.0


def _gaussian_window(window_size: int, sigma: float, channels: int) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32)
    g = torch.exp(-((coords - (window_size - 1) / 2.0) ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    g2 = torch.outer(g, g)
    g2 = g2 / g2.sum()
    return g2.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def _rw_psnr(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    diff = pred_u8.astype(np.float32) - gt_u8.astype(np.float32)
    mse = float(np.mean(diff * diff))
    return float("inf") if mse <= 1e-10 else float(10.0 * math.log10(255.0 * 255.0 / mse))


def _rw_ssim(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    x, y = _to_tensor_01(pred_u8), _to_tensor_01(gt_u8)
    c = x.shape[1]
    win = _gaussian_window(11, 1.5, c)
    pad = 11 // 2
    mux = F.conv2d(x, win, padding=pad, groups=c)
    muy = F.conv2d(y, win, padding=pad, groups=c)
    mxy, mx2, my2 = mux * muy, mux.pow(2), muy.pow(2)
    sx2 = F.conv2d(x * x, win, padding=pad, groups=c) - mx2
    sy2 = F.conv2d(y * y, win, padding=pad, groups=c) - my2
    sxy = F.conv2d(x * y, win, padding=pad, groups=c) - mxy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mxy + c1) * (2 * sxy + c2)) / (((mx2 + my2 + c1) * (sx2 + sy2 + c2)) + 1e-12)
    return float(ssim_map.mean().item())


def _lpips_u8(lpips_model, pred_u8: np.ndarray, gt_u8: np.ndarray, device) -> float:
    def t(a):
        return (torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).unsqueeze(0).float() / 255.0 * 2 - 1).to(device)
    with torch.no_grad():
        return float(lpips_model(t(pred_u8), t(gt_u8)).item())


def _view_tile_crop(src_hw: tuple[int, int], slot_wh: tuple[int, int], crop_y: float) -> tuple[int, int, int, int]:
    """Source rect ``(left, top, cw, ch)`` the tiler shows in a ``w x h`` slot (same integer math: a too-wide source
    loses both sides equally, a too-tall one loses rows split by ``crop_y``)."""
    H, W = (int(v) for v in src_hw)
    w, h = (int(v) for v in slot_wh)
    if W * h > H * w:
        cw, ch = H * w // h, H
    else:
        cw, ch = W, W * h // w
    return (W - cw) // 2, int((H - ch) * crop_y), cw, ch


def _common_fov_source_rect(src_hw: tuple[int, int], crop_y: float) -> tuple[float, float, float, float]:
    """The 4:3 source region ``(x0, y0, x1, y1)`` a camera shows in every supported cell aspect (1:1, 4:3): the
    intersection of both tiler crops, then its largest 4:3 sub-rectangle (centred horizontally, placed vertically by
    ``crop_y``)."""
    H, W = (float(v) for v in src_hw)
    x0, y0, x1, y1 = 0.0, 0.0, W, H
    for aw, ah in _FOV_CELL_ASPECTS:
        if W * ah > H * aw:
            cw, ch = H * aw / ah, H
        else:
            cw, ch = W, W * ah / aw
        left, top = (W - cw) / 2.0, (H - ch) * crop_y
        x0, y0, x1, y1 = max(x0, left), max(y0, top), min(x1, left + cw), min(y1, top + ch)
    fw, fh = _FOV_ASPECT
    iw, ih = x1 - x0, y1 - y0
    if iw * fh > ih * fw:  # wider than 4:3 -> trim both sides
        w = ih * fw / fh
        return x0 + (iw - w) / 2.0, y0, x0 + (iw + w) / 2.0, y1
    h = iw * fh / fw  # taller than 4:3 -> keep rows at the anchor
    top = y0 + (ih - h) * crop_y
    return x0, top, x1, top + h


def fov_region(src_hw: tuple[int, int], slot_rect: tuple[int, int, int, int],
               crop_y: float = 0.5) -> tuple[int, int, int, int]:
    """Canvas-pixel rect ``(x0, y0, x1, y1)`` of the common 4:3 field of view inside a slot ``(x, y, w, h)``."""
    sx, sy, w, h = (int(v) for v in slot_rect)
    left, top, cw, ch = _view_tile_crop(src_hw, (w, h), crop_y)
    fx0, fy0, fx1, fy1 = _common_fov_source_rect(src_hw, crop_y)
    kx, ky = w / cw, h / ch

    def px(v: float, lo: int, hi: int) -> int:
        return max(lo, min(hi, int(math.floor(v + 0.5))))

    x0, x1 = px((fx0 - left) * kx, 0, w), px((fx1 - left) * kx, 0, w)
    y0, y1 = px((fy0 - top) * ky, 0, h), px((fy1 - top) * ky, 0, h)
    return sx + x0, sy + y0, sx + x1, sy + y1


def _crop(frames_u8: np.ndarray, region: tuple[int, int, int, int], out_wh: tuple[int, int] | None = None):
    """(T, H, W, 3) uint8 -> the ``(x0, y0, x1, y1)`` crop; resized (antialiased bilinear) to ``out_wh`` if given."""
    x0, y0, x1, y1 = (int(v) for v in region)
    crop = np.ascontiguousarray(frames_u8[:, y0:y1, x0:x1, :3])
    if out_wh is None or crop.shape[1:3] == (int(out_wh[1]), int(out_wh[0])):
        return crop
    t = torch.from_numpy(crop).permute(0, 3, 1, 2).float()
    t = F.interpolate(t, size=(int(out_wh[1]), int(out_wh[0])), mode="bilinear", align_corners=False, antialias=True)
    return t.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()


METRIC_COLUMNS = {
    "psnr": "PSNR (dB) of the tp0 cell at native canvas resolution (512x384), mean over the segment's frames",
    "ssim": "SSIM of the tp0 cell (512x384)",
    "lpips": "LPIPS (AlexNet) of the tp0 cell (512x384)",
    "psnr_fov": "PSNR of the tp0 camera's common 4:3 field of view resized to 256x192",
    "ssim_fov": "SSIM of the same 256x192 crop",
    "lpips_fov": "LPIPS of the same 256x192 crop",
}


def segment_metrics(pred_u8: np.ndarray, gt_u8: np.ndarray, cell: tuple[int, int, int, int],
                    fov: tuple[int, int, int, int], lpips_model, device) -> dict:
    """Per-frame metrics of one segment's tp0 camera, averaged over its frames. ``pred_u8`` / ``gt_u8``: (T, H, W, 3)
    uint8 canvases; ``cell`` / ``fov``: canvas rects ``(x0, y0, x1, y1)`` of the tp0 cell and its common field of
    view. Keys: ``num_frames_eval`` + ``METRIC_COLUMNS``."""
    n = min(len(pred_u8), len(gt_u8))
    p_all, g_all = pred_u8[:n], gt_u8[:n]
    if p_all.shape[1:3] != g_all.shape[1:3]:          # decoded size != canvas: resize the prediction
        size = (g_all.shape[2], g_all.shape[1])
        p_all = np.stack([np.array(Image.fromarray(p).resize(size, resample=Image.BICUBIC)) for p in p_all])

    def mean(vals):
        return float(np.mean(vals)) if len(vals) else float("nan")

    out = {"num_frames_eval": n}
    for suffix, region, wh in (("", cell, None), ("_fov", fov, FOV_WH)):
        p, g = _crop(p_all, region, wh), _crop(g_all, region, wh)
        out[f"psnr{suffix}"] = mean([_rw_psnr(p[i], g[i]) for i in range(n)])
        out[f"ssim{suffix}"] = mean([_rw_ssim(p[i], g[i]) for i in range(n)])
        out[f"lpips{suffix}"] = (mean([_lpips_u8(lpips_model, p[i], g[i], device) for i in range(n)])
                                 if lpips_model is not None else float("nan"))
    return out


# ------------------------------------------------------------------ rollout
def _gen_window(model, ep_frames, gen_frames, actions: eval_actions.EvalActions, caption, calib_v, calib_a, start,
                args, device):
    """Generate ONE window whose current frame is ``start``: current + history from ``gen_frames`` (ground truth in
    round 0, the model's own frames after a closed-loop write-back), the ground truth for the metrics from
    ``ep_frames``. Returns ``(pred_u8, gt_u8)``, each (P+1, H, W, 3) uint8: the decoded current+future item and its
    ground truth (the conditioning current frame included)."""
    T = ep_frames.shape[0]
    H, P, S = args.num_history_frames, args.num_pred_frames, args.history_frame_stride

    def clamp(x):
        return max(0, min(int(x), T - 1))

    cf_idx = [clamp(start)] + [clamp(start + 1 + j) for j in range(P)]           # current + P future (clamped)
    cf_frames = torch.stack([gen_frames[clamp(start)]]
                            + [ep_frames[clamp(start + 1 + j)] for j in range(P)], dim=1)   # (C,P+1,h,w)
    items_v = list(calib_v) if calib_v is not None else []
    items_a = list(calib_a) if calib_a is not None else []
    if H > 1:
        hist_idx = history_indices(start, T, H, S)
        hist_frames = torch.stack([gen_frames[i] for i in hist_idx], dim=1)
        items_v.append(_to_u8(hist_frames))
        items_a.append(torch.from_numpy(actions.item(hist_idx)))
    items_v.append(_to_u8(cf_frames))                                           # current+future item LAST
    items_a.append(torch.from_numpy(actions.item(cf_idx)))
    batch = build_fdm_batch_multiitem(model, items_v, items_a, caption, device, fps=args.fps)
    with torch.no_grad():
        outputs = model.generate_samples_from_batch(
            batch, guidance=1.0, action_guidance=args.action_cfg_scale, seed=[args.seed], num_steps=args.num_steps,
            shift=args.shift, action_null_scope=args.action_null_scope)
        dec = model.decode(outputs["vision"][0])[0].clamp(-1, 1)             # (C,P+1,h,w)
    pred_u8 = (((dec.float().permute(1, 2, 3, 0) + 1) / 2 * 255).round().clamp(0, 255).byte().cpu().numpy())
    gt_win = torch.stack([ep_frames[clamp(start + i)] for i in range(P + 1)], dim=0)  # (P+1,C,h,w) clamped
    gt_u8 = (((gt_win.float().permute(0, 2, 3, 1) + 1) / 2 * 255).round().clamp(0, 255).byte().cpu().numpy())
    return pred_u8, gt_u8


def rollout_episode(model, ep_frames, actions: eval_actions.EvalActions, caption, calib_v, calib_a, args, device):
    """Segment ``s`` starts at frame ``s * num_pred_frames``; per segment run ``num_rollout_rounds`` rounds (round 0
    teacher-forced, each later round with the model's own frames written back as history) and stitch them, dropping
    the 1-frame overlap. Returns ``[(segment_index, start_frame, pred_u8 (L, H, W, 3), gt_u8 (L, H, W, 3)), ...]``."""
    T = ep_frames.shape[0]
    stride = max(1, int(args.num_pred_frames))
    rounds = max(1, int(args.num_rollout_rounds))
    out_segs = []
    for seg_idx in range(max(1, math.ceil(T / float(stride)))):
        roll_start = seg_idx * stride
        if roll_start >= T - 1:              # no real future frame to predict
            break
        gen_frames = ep_frames.clone() if rounds > 1 else ep_frames
        pred_acc, gt_acc = [], []
        for r in range(rounds):
            start = roll_start + r * stride
            if start >= T - 1:               # a later round would start past the last real frame
                break
            pred_u8, gt_u8 = _gen_window(model, ep_frames, gen_frames, actions, caption, calib_v, calib_a, start,
                                         args, device)
            if rounds > 1:                   # write the generated frames back for the next closed-loop round
                for i in range(min(pred_u8.shape[0], gen_frames.shape[0] - start)):
                    fr = pred_u8[i].astype(np.float32) / 255.0 * 2.0 - 1.0
                    gen_frames[start + i] = torch.from_numpy(fr).permute(2, 0, 1).to(gen_frames)
            skip = 0 if r == 0 else 1
            m = min(pred_u8.shape[0], gt_u8.shape[0])
            pred_acc.extend(pred_u8[i] for i in range(skip, m))
            gt_acc.extend(gt_u8[i] for i in range(skip, m))
        if pred_acc:
            out_segs.append((seg_idx, roll_start, np.stack(pred_acc, 0), np.stack(gt_acc, 0)))
    return out_segs


def _save_sbs_video(path, pred_u8, gt_u8, fps=30):
    """``[GT | prediction]`` side by side, padded to equal length (the last frame repeated)."""
    n = max(len(pred_u8), len(gt_u8))

    def _pad(a):
        return a if len(a) >= n else np.concatenate([a, np.repeat(a[-1:], n - len(a), axis=0)], axis=0)

    g, p = _pad(gt_u8), _pad(pred_u8)
    imageio.mimwrite(path, [np.concatenate([g[i], p[i]], axis=1) for i in range(n)], fps=fps, macro_block_size=1)


# ------------------------------------------------------------------ per-view evaluation
_SCHEMA = ["episode", "leaf", "segment_index", "start_frame", "num_frames_eval", *METRIC_COLUMNS, "action_source",
           "calib_source"]
SETTINGS_FILE = "_settings.json"  # per view: how its episodes are conditioned (resume guard)


def eval_settings(args, mv: mve.MultiviewEval, caption: str) -> dict:
    """Everything that determines what an episode's predictions are conditioned on (recorded in summary.json; a
    view directory is only resumed by a run with the same settings)."""
    return {
        "camera_view": mv.tp0_camera,
        "canvas": mv.describe(),
        "caption": caption,
        "num_history_frames": int(args.num_history_frames),
        "history_frame_stride": int(args.history_frame_stride),
        "history_padding": "train",
        "num_pred_frames": int(args.num_pred_frames),
        "fps": float(args.fps),
        "use_calibration": bool(args.use_calibration),
        "calib_null": bool(args.calib_null),
        "calib_segments": int(args.calib_segments),
        "calib_seg_len": int(args.calib_seg_len),
        "action_space": "command [dx dy dz cm, roll pitch yaw deg (extrinsic xyz), gripper_open]",
        "num_rollout_rounds": int(args.num_rollout_rounds),
        "num_steps": int(args.num_steps),
        "action_cfg_scale": float(args.action_cfg_scale),
        "action_null_scope": str(args.action_null_scope),
        "shift": float(args.shift),
        "seed": int(args.seed),
    }


def _check_resume(out_view_dir: Path, settings: dict, rank: int) -> None:
    """Refuse to resume a view directory whose episodes were built with other settings; record ours."""
    path = out_view_dir / SETTINGS_FILE
    if path.exists():
        try:
            prior = json.loads(path.read_text())
        except ValueError:
            prior = None
        if prior is not None and prior != settings:
            diff = sorted(k for k in set(prior) | set(settings) if prior.get(k) != settings.get(k))
            raise SystemExit(f"{out_view_dir} holds episodes evaluated with other settings ({diff}); "
                             "use a new --tag or --out")
    elif rank == 0:
        path.write_text(json.dumps(settings, indent=2))


def _episode_calibration(leaf, ep_frames, args, mv, plan, device):
    """``(calib_v, calib_a, source)`` of an episode (None items without --use-calibration). --calib-null gives the
    zeroed slots without reading the clip; otherwise a missing clip raises FileNotFoundError."""
    if not args.use_calibration:
        return None, None, None
    if args.calib_null:
        vids, acts = build_null_calib_items(args, device, ep_frames)
        return vids, acts, "null"
    calib_dir = resolve_calib_dir(leaf, args.calib_dirname, mv.tp0_camera)
    if calib_dir is None:
        for c in (os.path.join(leaf, args.calib_dirname), os.path.join(os.path.dirname(leaf.rstrip("/")),
                                                                         args.calib_dirname)):
            if os.path.isfile(os.path.join(c, mv.tp0_camera, "video.mp4")):
                raise FileNotFoundError(f"{c} has no {eval_actions.FILE_NAME} (see the errors that "
                                        "examples/prepare_eval_actions.py listed for it)")
        raise FileNotFoundError(f"no '{args.calib_dirname}' clip with camera {mv.tp0_camera} next to {leaf} "
                                "(pass --calib-null to run with zeroed calibration slots)")
    return build_calib_eval_items(calib_dir, args, device, mv, plan)


def _evaluate_episode(model, leaf, episode_name, episode_dir, mv, caption, args, lpips_model, device) -> list:
    """Roll out one episode, write its videos, return its metric rows."""
    ep_frames, actions, plan, src_hw = read_episode(leaf, mv, device)
    calib_v, calib_a, calib_source = _episode_calibration(leaf, ep_frames, args, mv, plan, device)
    segs = rollout_episode(model, ep_frames, actions, caption, calib_v, calib_a, args, device)
    x, y, w, h = mv.slot_rect(TP0, plan)
    cell = (x, y, x + w, y + h)
    fov = fov_region(src_hw[TP0], (x, y, w, h), 0.5)
    episode_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seg_idx, start_frame, pred_u8, gt_u8 in segs:
        m = segment_metrics(pred_u8, gt_u8, cell, fov, lpips_model, device)
        rows.append({"episode": episode_name, "leaf": os.path.realpath(leaf), "segment_index": seg_idx,
                     "start_frame": start_frame, **m, "action_source": actions.source, "calib_source": calib_source})
        if args.side_by_side:
            _save_sbs_video(str(episode_dir / f"seg{seg_idx:04d}_start{start_frame:06d}.mp4"),
                            _crop(pred_u8, cell), _crop(gt_u8, cell))
    return rows


def _col_avg(rows: list, key: str) -> float:
    """Mean over the finite values only (an identical frame gives an infinite PSNR)."""
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float)) and np.isfinite(r[key])]
    return float(np.mean(vals)) if vals else float("nan")


def _count(rows: list, key: str) -> dict:
    """``{value: number of episodes}`` of a per-episode row field."""
    per_episode = {r["episode"]: r.get(key) for r in rows}
    out: dict = {}
    for v in per_episode.values():
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


def _run_view_eval(model, leaves, mv, args, out_view_dir, settings, lpips_model, device, rank=0, world=1,
                   run_token=""):
    """Evaluate one camera view, data-parallel: rank r evaluates episodes ``leaves[r::world]`` (global index k ->
    ``episode_{k:04d}``) and writes each episode's videos + a ``_metrics.json`` marker, which makes the run resumable.
    Rank 0 then waits for every rank's ``.done_rank{r}`` marker and aggregates all episode markers into
    ``metrics_full_episode.csv`` + ``summary.json``; it returns the averages (other ranks return None)."""
    out_view_dir.mkdir(parents=True, exist_ok=True)
    view = mv.tp0_camera
    _check_resume(out_view_dir, settings, rank)
    caption = settings["caption"]
    n_done = n_resumed = 0
    skipped = {}
    for k in range(rank, len(leaves), world):
        leaf = leaves[k]
        episode_name = f"episode_{k:04d}"
        episode_dir = out_view_dir / episode_name
        done_marker = episode_dir / "_metrics.json"
        if _marker_rows(done_marker, leaf):
            n_resumed += 1
            continue
        try:
            rows = _evaluate_episode(model, leaf, episode_name, episode_dir, mv, caption, args, lpips_model, device)
        except (FileNotFoundError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e:
            # missing camera / calibration, unreadable or malformed data
            print(f"[{args.tag}/{view}][r{rank}] skip {episode_name} ({leaf}): {e!r}", flush=True)
            skipped[episode_name] = repr(e)
            continue
        done_marker.write_text(json.dumps(rows))       # after the videos -> "fully done"
        n_done += 1
        psnr = [r["psnr"] for r in rows if np.isfinite(r["psnr"])]
        print(f"[{args.tag}/{view}][r{rank}] {episode_name} ({k + 1}/{len(leaves)}) segs={len(rows)} "
              f"psnr={np.mean(psnr) if psnr else float('nan'):.2f} actions={rows[0]['action_source'] if rows else '-'}",
              flush=True)
    (out_view_dir / f"_skipped_rank{rank}.json").write_text(json.dumps(skipped, indent=1))
    (out_view_dir / f".done_rank{rank}").write_text(run_token)
    print(f"[{args.tag}/{view}][r{rank}] shard done: {n_done} new, {n_resumed} resumed, {len(skipped)} skipped",
          flush=True)
    if rank != 0:
        return None
    if world > 1:
        def _done(r):
            p = out_view_dir / f".done_rank{r}"
            return p.exists() and p.read_text() == run_token

        deadline = _time.time() + int(args.barrier_timeout)
        while _time.time() < deadline and not all(_done(r) for r in range(world)):
            _time.sleep(10)
        missing = [r for r in range(world) if not _done(r)]
        if missing:
            print(f"[{args.tag}/{view}] WARNING: ranks {missing} not done after {args.barrier_timeout} s; "
                  "aggregating what finished", flush=True)
    return _aggregate(out_view_dir, args, settings, world, leaves)


def _marker_rows(marker: Path, leaf: str) -> list:
    """The rows of an episode's ``_metrics.json`` if it holds a completed evaluation of ``leaf``, else []."""
    try:
        rows = json.loads(marker.read_text())
    except (OSError, ValueError):  # missing or partial marker
        return []
    leaf = os.path.realpath(leaf)
    return rows if rows and all(r.get("leaf") == leaf for r in rows) else []


def _aggregate(out_view_dir: Path, args, settings: dict, world: int, leaves: list) -> dict | None:
    """Rank 0: the markers of this run's episodes -> ``metrics_full_episode.csv`` + ``summary.json``; returns the
    averages."""
    view = settings["camera_view"]
    rows = []
    for k, leaf in enumerate(leaves):
        rows.extend(_marker_rows(out_view_dir / f"episode_{k:04d}" / "_metrics.json", leaf))
    skipped = {}
    for r in range(world):
        p = out_view_dir / f"_skipped_rank{r}.json"
        if p.exists():
            skipped.update(json.loads(p.read_text()))
    if not rows:
        print(f"[{args.tag}/{view}] NO segments evaluated ({len(skipped)} episodes skipped).", flush=True)
        return None
    metrics = list(METRIC_COLUMNS)
    with open(out_view_dir / "metrics_full_episode.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_SCHEMA)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, float("nan")) for c in _SCHEMA})
        w.writerow({"episode": "average", "segment_index": "", "start_frame": "",
                    "num_frames_eval": int(np.mean([r["num_frames_eval"] for r in rows])),
                    **{c: _col_avg(rows, c) for c in metrics}, "action_source": "", "calib_source": ""})
    avg = {c: _col_avg(rows, c) for c in metrics}
    episodes = sorted({r["episode"] for r in rows})
    per_episode = {e: {c: _col_avg([r for r in rows if r["episode"] == e], c) for c in metrics} for e in episodes}
    ep_avg = {c: _col_avg(list(per_episode.values()), c) for c in metrics}

    def rnd(d):
        return {c: (round(v, 5) if np.isfinite(v) else None) for c, v in d.items()}

    summary = {
        "tag": args.tag, "camera_view": view, "checkpoint": args.checkpoint, "eval_set": args.eval_set,
        "n_episodes": len(episodes), "n_segments": len(rows),
        "average_metrics": rnd(avg),
        "average_metrics_episode_weighted": rnd(ep_avg),
        "metric_columns": {**METRIC_COLUMNS,
                           "average_metrics": "mean over all segments (the CSV's 'average' row)",
                           "average_metrics_episode_weighted": "mean over episodes of their segment means"},
        "action_sources": _count(rows, "action_source"),
        "calib_sources": _count(rows, "calib_source"),
        "n_skipped": len(skipped), "skipped_episodes": skipped,
        "world_size": world,
        "settings": settings,
    }
    (out_view_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[{args.tag}/{view}] ===== {len(episodes)} episodes / {len(rows)} segments =====", flush=True)
    for c, v in avg.items():
        print(f"    {c:10s} = {v:.4f}", flush=True)
    print(f"[{args.tag}/{view}] output: {out_view_dir}", flush=True)
    return avg


# ------------------------------------------------------------------ CLI
def build_arg_parser() -> argparse.ArgumentParser:
    """The command line; the defaults are the released checkpoint's evaluation protocol."""
    ap = argparse.ArgumentParser(
        description="Full-episode video evaluation of the gripperhead forward-dynamics model. The defaults are the "
                    "released checkpoint's protocol: only --checkpoint, --eval-set, --camera-views and --tag are "
                    "normally needed.")

    g = ap.add_argument_group("model + I/O")
    g.add_argument("--checkpoint", required=True,
                   help="exported checkpoint dir (config.json + weights, e.g. the released one) or a raw training "
                        "DCP iteration dir (then pass --base-config-dir)")
    g.add_argument("--base-config-dir", default=None,
                   help="dir holding the base model's config.json; only for a raw training DCP")
    g.add_argument("--eval-set", required=True,
                   help="dir of episode leaves, searched recursively (a leaf holds <camera>/video.mp4 + actions.npz; "
                        "calibration clips are not episodes)")
    g.add_argument("--tag", required=True, help="run label; results go to <out>/<tag>/<camera>/")
    g.add_argument("--out", default="outputs/fdm_rollout_eval")
    g.add_argument("--vae-path", default=os.environ.get("WAN_VAE_PATH", ""),
                   help="local Wan2.2_VAE.pth (default $WAN_VAE_PATH); without it the config's object-store path "
                        "is used, which needs credentials")
    g.add_argument("--qwen-assets", default=os.environ.get("QWEN3VL_ASSETS", ""),
                   help="local text tokenizer / processor dir (default $QWEN3VL_ASSETS), so no HuggingFace "
                        "download is needed")

    g = ap.add_argument_group("episodes + cameras")
    g.add_argument("--camera-views", default="",
                   help="comma-separated camera dir names (e.g. 'side_rgb' or 'agentview_rgb,side_rgb'); each is "
                        "evaluated separately as the tp0 camera of the canvas. Empty = every non-wrist RGB camera "
                        "of the first episode")
    g.add_argument("--max-episodes", type=int, default=0, help="evaluate only the first N episodes (0 = all)")
    g.add_argument("--episode-list", default="",
                   help="JSON list (or text file, one per line) of episode leaf paths to evaluate, in that order, "
                        "instead of discovering --eval-set; relative paths resolve against --eval-set")
    g.add_argument("--calib-dirname", default="calibration",
                   help="calibration clip dir name, inside the leaf or next to it")

    g = ap.add_argument_group("canvas + conditioning (must match the trained checkpoint)")
    g.add_argument("--multiview-cell-size", type=int, default=512, help="strip cell width ([gripperhead])")
    g.add_argument("--multiview-cell-aspect", default="4x3", help="strip cell aspect W x H ([gripperhead])")
    g.add_argument("--num-history-frames", type=int, default=25,
                   help="frames of the history item (4n+1; 1 = no history item)")
    g.add_argument("--history-frame-stride", type=int, default=3, help="frame stride of the history item")
    g.add_argument("--num-pred-frames", type=int, default=16, help="frames generated per window")
    g.add_argument("--fps", type=float, default=15.0, help="conditioning fps")
    g.add_argument("--use-calibration", action=argparse.BooleanOptionalAction, default=True,
                   help="prepend the calibration items (--no-use-calibration drops the slots entirely)")
    g.add_argument("--calib-null", action="store_true",
                   help="keep the calibration slots but zero their content (the history-only setting; training's "
                        "calibration-dropped case). Also runs episodes that have no calibration clip")
    g.add_argument("--calib-segments", type=int, default=12, choices=[6, 12],
                   help="calibration items: 12 = both directions of each DoF, 6 = one direction (the clips' "
                        "actions.npz must list this many slots; the published sets list 12 of 5 frames)")
    g.add_argument("--calib-seg-len", type=int, default=5, help="frames per calibration item")

    g = ap.add_argument_group("sampling + rollout")
    g.add_argument("--num-steps", type=int, default=35, help="sampling steps per window")
    g.add_argument("--action-cfg-scale", type=float, default=5.0,
                   help="classifier-free guidance on the actions (1.0 = one forward per step, no guidance)")
    g.add_argument("--action-null-scope", default="last", choices=list(ACTION_NULL_SCOPES),
                   help="action blocks the guidance's null branch zeroes: 'last' = only the current+future item's "
                        "(as training's action dropout), 'all' = every block")
    g.add_argument("--shift", type=float, default=5.0, help="sampler timestep shift")
    g.add_argument("--num-rollout-rounds", type=int, default=1,
                   help="rounds per segment: 1 = teacher forcing (ground-truth history); N > 1 feeds the model's "
                        "own frames back as history for N-1 more rounds (closed loop; rounds that would start after "
                        "the last frame are not run). Changes what is measured")
    g.add_argument("--seed", type=int, default=0)

    g = ap.add_argument_group("output + runtime")
    g.add_argument("--no-lpips", action="store_true", help="skip LPIPS (its columns become nan)")
    g.add_argument("--no-side-by-side", dest="side_by_side", action="store_false",
                   help="do not write the per-segment [GT | prediction] videos")
    g.add_argument("--compile", dest="compile_model", action=argparse.BooleanOptionalAction, default=False,
                   help="torch.compile the model (faster after a warm-up; off by default)")
    g.add_argument("--barrier-timeout", type=int, default=1800,
                   help="seconds rank 0 waits for the other ranks before aggregating (multi-GPU only)")
    ap.set_defaults(side_by_side=True)
    return ap


def set_encode_exact_durations(model, durations) -> None:
    """Every separate VAE item (calibration, history, current+future) must be encoded at its exact length, else the
    per-item latent counts (and the sequence plan) differ from training's ``encode_exact_durations``."""
    dur = sorted({int(d) for d in durations})
    tok = model.tokenizer_vision_gen
    tok.encode_exact_durations = list(dur)
    if hasattr(tok, "model") and hasattr(tok.model, "_encode_exact_durations"):
        tok.model._encode_exact_durations = set(dur)


def main(argv: list[str] | None = None, device: str = "cuda") -> None:
    """Run the evaluation (``argv``: the command line without the program name; ``device``: this rank's device)."""
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.num_history_frames > 1 and (args.num_history_frames - 1) % 4:
        ap.error("--num-history-frames must be 1 or 4n+1")
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    save_dir = Path(args.out) / args.tag
    save_dir.mkdir(parents=True, exist_ok=True)

    views = [v.strip() for v in args.camera_views.split(",") if v.strip()]
    if args.episode_list:
        leaves = read_episode_list(args.episode_list, args.eval_set)
        missing = [d for d in leaves if not os.path.isdir(d)]
        if missing:
            print(f"[{args.tag}] WARNING: {len(missing)} listed episodes do not exist, e.g. {missing[:3]}", flush=True)
    else:
        leaves = discover_leaves(args.eval_set, args.calib_dirname, tuple(views))
        if not leaves and views and discover_leaves(args.eval_set, args.calib_dirname):
            cameras = sorted({v for d in discover_leaves(args.eval_set, args.calib_dirname) for v in _list_views(d)})
            raise SystemExit(f"[{args.tag}] no episode under {args.eval_set} has a camera in {views} (found: "
                             f"{cameras}); check --camera-views")
        if not leaves:
            raise SystemExit(f"[{args.tag}] no episode leaf (<camera>/video.mp4 + {eval_actions.FILE_NAME}) under "
                             f"{args.eval_set}. The published sets ship {eval_actions.FILE_NAME}; for a set of your "
                             "own, examples/prepare_eval_actions.py writes it from pose.pkl / physical_state.npz")
    if args.max_episodes > 0:
        leaves = leaves[: args.max_episodes]
    if not views:
        views = next((vs for d in leaves for vs in [_list_views(d, non_wrist_only=True)] if vs), [])
    if not views:
        raise SystemExit(f"[{args.tag}] no camera views found under {args.eval_set}; pass --camera-views")
    mvs = {v: build_strip_eval(v, cell_size=args.multiview_cell_size, cell_aspect=args.multiview_cell_aspect,
                               calib_dirname=args.calib_dirname) for v in views}
    view_leaves = {v: [d for d in leaves if os.path.isfile(os.path.join(d, v, "video.mp4"))] for v in views}
    if not any(view_leaves.values()):
        raise SystemExit(f"[{args.tag}] none of the {len(leaves)} episodes under {args.eval_set} has a camera in "
                         f"{views}; check --camera-views")
    some_mv = next(iter(mvs.values()))
    caption = eval_caption(args.num_pred_frames, args.fps, some_mv.canvas_wh[1], some_mv.canvas_wh[0])
    print(f"[{args.tag}] {len(leaves)} episodes | views={views} | canvas={some_mv.tier} | caption={caption!r}",
          flush=True)

    lpips_model = None
    if not args.no_lpips:
        try:
            import lpips
            lpips_model = lpips.LPIPS(net="alex").to(device).eval()
        except Exception as e:
            print(f"[{args.tag}] LPIPS unavailable ({e!r}); its columns will be nan", flush=True)

    model = load_model(args.checkpoint, args.base_config_dir, args.vae_path, args.qwen_assets, args.compile_model)
    dur = [args.num_pred_frames + 1]
    if args.num_history_frames > 1:
        dur.append(args.num_history_frames)
    if args.use_calibration:
        dur.append(args.calib_seg_len)
    set_encode_exact_durations(model, dur)

    combined = {}
    for view in views:
        if not view_leaves[view]:
            print(f"[{args.tag}/{view}] no episode has this camera; skipping", flush=True)
            continue
        settings = {**eval_settings(args, mvs[view], caption), "checkpoint": args.checkpoint}
        avg = _run_view_eval(model, view_leaves[view], mvs[view], args, save_dir / view, settings, lpips_model,
                             device, rank, world, run_token=_RUN_TOKEN)
        if avg is not None:
            combined[view] = avg
    if rank != 0:
        return
    if not combined:
        raise SystemExit(f"[{args.tag}] no view produced any evaluated segment")
    (save_dir / "summary_by_view.json").write_text(json.dumps(
        {"tag": args.tag, "checkpoint": args.checkpoint, "views": views,
         "average_metrics_by_view": {v: {c: (round(x, 5) if np.isfinite(x) else None) for c, x in a.items()}
                                     for v, a in combined.items()}}, indent=2))
    for v, a in combined.items():
        print(f"    {v:20s} psnr={a['psnr']:.3f} ssim={a['ssim']:.4f} lpips={a['lpips']:.4f}", flush=True)


if __name__ == "__main__":
    main()
