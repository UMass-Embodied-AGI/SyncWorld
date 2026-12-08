# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Gripperhead forward-dynamics SFT dataset.

Reads the "gripperhead" folder format shared by the RoboCasa / LIBERO / RLBench exports -- episode leaf dirs
(``expert/``, ``counterfactual_*/``, ``perturb_*/``) that contain ``<cam>_rgb/video.mp4`` + ``pose.pkl``
(``gripper_matrix (T,4,4)`` + ``gripper_open (T,)``) (+ optional ``physical_state.npz`` and ``contacts.json``) --
and emits Cosmos3 action samples for **forward-dynamics** training (past video + future
actions -> future video) or inverse dynamics. The format is described in docs/dataset_gripperhead.md.

Each sample is a list of separately encoded items: with ``use_calibration`` (the shipped recipe)
``calib_num_segments`` calibration segments cut from the episode's calibration sweep, then ``num_history_frames``
HISTORY frames sampled sparsely (every ``history_frame_stride`` real frames, ending at the anchor), then the current
frame + ``num_pred_frames`` PREDICTION frames sampled densely (stride 1). Each item carries its action block, 7D
``[dpos cm (3), deuler_xyz deg (3), gripper_open]`` by default (``action_rotation_format`` selects other rotations).

Segment sampling can be **contact-biased**: with ``contact_bias_prob`` the window
is shifted to contain a robot-object contact onset/release moment (read from
``contacts.json``; gripper keyframes are NOT used).

**Multi-camera tiling** (``multiview_layout="strip"``, the shipped recipe): the leaf's third-person cameras
(``<main>``, ``<main>_1``, ...) and its wrist camera are tiled into ONE frame per timestep (see ``view_tiling.py``),
e.g. three 512x384 cells -> a 1536x384 canvas. One slot assignment / view dropout / crop anchor draw per sample is
shared by the calibration, history and current+future items. :meth:`GripperheadFDMDataset.multiview_eval_tiler`
builds a composition-only tiler so evaluation canvases are byte-identical to training items.

**Command actions** (``action_source="command"``, the shipped recipe): every action block (history,
current+future, calibration, the single-item clip) is the rollout's native controller COMMAND, unit-converted to
[cm (3), euler_xyz deg (3), gripper_open] in the robot base frame -- robosuite OSC_POSE rows from
``physical_state.npz`` (robocasa / robomimic), else pose-derived pseudo-commands from the realized poses (RLBench and
any leaf without ``physical_state.npz``) -- instead of the realized body-frame pose delta. Axis augmentation then
conjugates the command vectors. See ``command_actions.py``. ``"pose"`` keeps the realized body-frame pose deltas.

Null action (CFG): with ``p_null_action``, forward-dynamics training samples replace the future-driving action
block with zeros and gripper = -1, an out-of-range sentinel (an all-zero euler action is a valid "stay still");
history and calibration actions are kept. The model learns it as the action-CFG unconditional branch.

Discovery reads each root's ``episodes_cache.json`` (flat ``[{"path", "episode"}]``), or walks the root for episode
leaves and writes that cache, so RoboCasa / LIBERO / RLBench all load through the same class.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import random
from collections import Counter
from typing import Any, NamedTuple, Optional, Sequence

import imageio.v3 as iio
import numpy as np
import torch
import torchvision.transforms.v2 as T
from PIL import Image
from torch.utils.data import Dataset

from cosmos_framework.data.vfm.action import command_actions, view_tiling
from cosmos_framework.data.vfm.action.action_spec import Gripper, Pos, Rot, build_action_spec
from cosmos_framework.data.vfm.action.calib_segments import build_calib_segment_indices
from cosmos_framework.data.vfm.action.datasets.action_sft_dataset import ActionSFTDataset
from cosmos_framework.data.vfm.action.domain_utils import get_domain_id
from cosmos_framework.data.vfm.action.pose_utils import compute_idle_frames, pose_abs_to_rel
from cosmos_framework.data.vfm.action.transforms import ActionTransformPipeline
from cosmos_framework.utils import log

# Single main-camera candidates (priority order); the wrist is a separate, optional view.
_RGB_CANDIDATES = (
    "agentview_rgb", "front_rgb", "base_camera_rgb", "render_camera_rgb", "left_rgb", "side_rgb", "rgb",
)
_WRIST_CANDIDATES = ("wrist_rgb", "eye_in_hand_rgb", "hand_rgb")

_MODE = "forward_dynamics"


class _NoCameraShown(ValueError):
    """Multi-camera tiling found none of the sample's shown cameras under a dir. Raised for a calibration dir that
    lacks every surviving camera: the calib path then uses the null placeholder instead of all-black items."""


def _restore_ffmpeg_log_callback() -> None:
    """Route FFmpeg's log output back to its own C callback before a PyAV decode.

    Importing torchvision switches PyAV to a PYTHON log callback (torchvision/io/video.py calls
    ``av.logging.set_level(ERROR)``). On a corrupt h264 stream FFmpeg's frame threads then need the GIL to log while
    the decoding thread holds it in ``container.close()``, so a DataLoader worker can deadlock forever. With the C
    callback the same file raises InvalidDataError quickly. Called per decode: it is cheap and stays correct if
    anything re-installs the Python callback later."""
    try:
        import av

        av.logging.restore_default_callback()
    except Exception:  # no PyAV -> the pyav plugin fails below and the ffmpeg fallback is used
        pass


_PYAV_FALLBACK_WARNINGS_LEFT = 20  # per worker process


def _warn_pyav_fallback(video_path: str, err: Exception) -> None:
    # Every rank, rate-limited: a corrupt clip lives on exactly one rank's episode shard, so a
    # rank-0-only warning would never name it.
    global _PYAV_FALLBACK_WARNINGS_LEFT
    if _PYAV_FALLBACK_WARNINGS_LEFT > 0:
        _PYAV_FALLBACK_WARNINGS_LEFT -= 1
        log.warning(
            f"[GripperheadFDMDataset] PyAV could not decode {video_path} ({type(err).__name__}: {err}); "
            "falling back to the ffmpeg plugin",
            rank0_only=False,
        )


# Task-neutral seed used whenever an episode has no REAL language instruction. It is NOT derived from the
# leaf path: a directory name would teach the text slot a scene / episode-identity label instead of a goal.
# It is non-empty because ViewpointTextInfo / DurationFPSTextTimeStamps / ResolutionTextInfo skip an empty
# caption (their CFG-null path), which would drop the viewpoint / duration / FPS / resolution metadata too.
NEUTRAL_CAPTION_SEED = "A robot arm interacts with the scene."


def _caption_from_path(path: str) -> str:
    """Derive a caption from a dataset leaf path when no real instruction exists.

    LIBERO is the one source whose *filename* genuinely encodes the language
    instruction (``..._demo`` components), so that instruction is still
    recovered. Every other source falls back to :data:`NEUTRAL_CAPTION_SEED`
    rather than to its directory name.
    """
    parts = path.replace("\\", "/").split("/")
    # LIBERO: a REAL instruction is embedded in a "libero_..._demo" component.
    for part in parts:
        if "libero" in part.lower() and "__" in part:
            segment = part.split("__", 1)[1].removesuffix("_demo")
            tokens = segment.split("_")
            while tokens and (
                tokens[0].isupper()
                or tokens[0].lower().endswith("scene")
                or any(character.isdigit() for character in tokens[0])
            ):
                tokens.pop(0)
            if tokens:
                return " ".join(tokens).replace("_", " ").strip().lower()

    return NEUTRAL_CAPTION_SEED


def load_gripperhead_caption(leaf: str) -> str:
    """Load an episode's real language instruction, falling back to its path.

    Reads ``lang`` (or another instruction key) from the leaf's ``metadata.json``, else ``lang`` from
    ``base_init.pkl`` in the leaf or its parent, else derives it from the path (``_caption_from_path``).
    """

    metadata_path = os.path.join(leaf, "metadata.json")
    try:
        with open(metadata_path, encoding="utf-8") as file:
            metadata = json.load(file)
        if isinstance(metadata, dict):
            for key in ("lang", "instruction", "language_instruction", "ai_caption"):
                value = metadata.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    except (OSError, json.JSONDecodeError, TypeError):
        pass

    for base_init_path in (
        os.path.join(leaf, "base_init.pkl"),
        os.path.join(os.path.dirname(leaf), "base_init.pkl"),
    ):
        try:
            with open(base_init_path, "rb") as file:
                base_init = pickle.load(file)
            value = base_init.get("lang") if isinstance(base_init, dict) else None
            if isinstance(value, str) and value.strip():
                return value.strip()
        except (OSError, pickle.UnpicklingError, EOFError, AttributeError, TypeError):
            pass

    return _caption_from_path(leaf)


def sample_history_real_frames(
    rng: random.Random,
    *,
    minimum: int,
    maximum: int,
    available: int,
) -> int:
    """Draw the number of real sparse-history frames used by training/eval."""
    minimum = max(0, min(int(minimum), int(maximum)))
    maximum = max(0, int(maximum))
    available = max(0, int(available))
    return min(rng.randint(minimum, maximum), available)


def build_padded_sparse_history_indices(
    *,
    anchor: int,
    num_history_frames: int,
    history_frame_stride: int,
    num_real_frames: int,
) -> list[int]:
    """Build training-style sparse history followed by last-frame tail padding."""
    history_length = max(0, int(num_history_frames))
    stride = max(1, int(history_frame_stride))
    available = max(0, int(anchor) // stride)
    num_real = max(0, min(int(num_real_frames), history_length, available))
    real = [int(anchor) - stride * (num_real - index) for index in range(num_real)]
    if not real:
        return [int(anchor)] * history_length
    return real + [real[-1]] * (history_length - len(real))


# ------------------------------------------------------------------ command actions (action_source="command")
ACTION_SOURCES = ("pose", "command")


def parse_action_source(value: Any) -> str:
    """``pose`` (also '' / None) or ``command``; anything else raises."""
    v = str("pose" if value is None else value).strip().lower()
    if v in ("", "pose"):
        return "pose"
    if v == "command":
        return "command"
    raise ValueError(f"action_source must be one of {ACTION_SOURCES}, got {value!r}")


def read_physical_state_commands(path: str) -> tuple[np.ndarray, Optional[dict]]:
    """``physical_state.npz`` -> (raw ``action`` rows [T, width], the registry's ``robot.action_split_indexes`` or
    None). Only these two members are decompressed."""
    with np.load(path, allow_pickle=False) as z:
        if "action" not in z.files:
            raise KeyError(f"no 'action' member in {path}")
        action = np.asarray(z["action"])
        split = None
        if "registry_json" in z.files:
            try:
                registry = json.loads(bytes(z["registry_json"]).decode())
                split = ((registry or {}).get("robot") or {}).get("action_split_indexes") or None
            except (ValueError, TypeError, AttributeError):
                split = None
    return action, split


def command_rows_to_steps(action: np.ndarray, split: Optional[dict], total: int, initial_open: float,
                          where: str = "") -> command_actions.CommandSteps:
    """Raw sim command rows -> CommandSteps. The layout comes from the registry split (or the width: 12 = PandaOmron,
    7 = Panda); the strict guard raises when a PandaOmron row carries base / torso / mode commands, which a 7D arm
    action cannot express. The rows must match the rollout's ``total`` frames. Leading gripper holds (robomimic
    calibration / freeze suffixes are 0 = hold) take ``initial_open``, the frame-0 pose.pkl state."""
    a = np.asarray(action)
    if a.ndim != 2 or len(a) != int(total):
        raise ValueError(f"{where}: command rows of shape {a.shape} for {total} frames")
    layout = command_actions.layout_from_split_indexes(split, a.shape[1])
    return command_actions.command_steps(a, layout, strict=True, initial_open=float(initial_open))


def sim_command_steps(path: str, total: int, initial_open: float) -> command_actions.CommandSteps:
    """One sim rollout's (or calibration clip's) ``physical_state.npz`` commands -> CommandSteps
    (``command_rows_to_steps``)."""
    action, split = read_physical_state_commands(path)
    return command_rows_to_steps(action, split, total, initial_open, path)


class LeafCommands(NamedTuple):
    """A rollout's native commands: per-step rows + the alignment kind + the frame-0 gripper state."""

    steps: command_actions.CommandSteps
    kind: str            # "expert" (off 0: frame t recorded before command t) | "counterfactual" | "calibration"
    initial_open: float  # gripper state before the first command (expert frame-0 pads)
    source: str          # "sim" (physical_state.npz) | "fallback" (pose-derived pseudo-commands)


class _PoseItemActions:
    """``action_source=pose``: one sample's (axis-augmented) poses; ``item(frames)`` ==
    ``_action_from_poses(mats[frames], gopen[frames])``."""

    source = "pose"

    def __init__(self, ds: "GripperheadFDMDataset", mats: np.ndarray, gopen: np.ndarray) -> None:
        self._ds, self.mats, self._gopen = ds, mats, gopen

    def item(self, frames: Sequence[int]) -> torch.Tensor:
        idx = list(frames)
        return self._ds._action_from_poses(self.mats[idx], self._gopen[idx])


class _CommandItemActions:
    """``action_source=command``: one sample's (conjugated) command steps; ``item(frames)`` is the (L-1, 7) block of
    the item whose frames are ``frames`` (row j = the commands moving frames[j] -> frames[j+1]; a repeated pad frame is
    zero motion with the gripper carried). ``mats`` stays the raw poses (initial_pose)."""

    def __init__(self, steps: command_actions.CommandSteps, kind: str, initial_open: float, mats: np.ndarray,
                 source: str) -> None:
        self.steps, self.kind, self.initial_open, self.mats, self.source = steps, kind, float(initial_open), mats, source

    def item(self, frames: Sequence[int]) -> torch.Tensor:
        return torch.from_numpy(command_actions.action7_for_frames(
            self.steps, [int(f) for f in frames], self.kind, initial_open=self.initial_open))


class GripperheadFDMDataset(Dataset):
    """Forward-dynamics samples from the gripperhead folder format.

    Each ``__getitem__`` returns a dict matching the Cosmos action contract; the surrounding
    :class:`ActionSFTDataset` + :class:`ActionTransformPipeline` then resize the
    video, build the forward-dynamics ``SequencePlan`` (with ``num_history_frames``
    conditioning frames), and pad the action to ``max_action_dim``.
    """

    # Whether the instruction-free (NEUTRAL_CAPTION_SEED) rule may apply to this dataset at all.
    # True here: this class IS the FDM/IDM pretraining source, which is instruction-free by design.
    # A downstream subclass that must keep real task language sets this to False.
    _ALLOW_NEUTRAL_CAPTION: bool = True

    # Class-level defaults: the sample path reads them, and instances built without __init__ (tests use
    # object.__new__, the eval tiler sets only what composition needs) must read as "off".
    cf_breakpoint_anchor: bool = False
    _cur_photo: Optional[dict] = None
    action_source: str = "pose"
    multiview_layout: str = "none"
    _cur_mv: Optional[dict] = None                 # this sample's {"slots", "dropped"[, "crop_y"]}
    _mv_frames: Optional[dict] = None              # this sample's decoded side views, path -> frames

    def __init__(
        self,
        roots: list[str] | str,
        *,
        # num_history_frames == 1 -> plain current+future (one joint VAE clip).
        # num_history_frames  > 1 -> history is a SEPARATE VAE item: H sparse (stride) frames
        #   strictly BEFORE the current frame (fully conditioning) + a current+future item
        #   ([current]+num_pred_frames) whose future latents are generated. H must be 4n+1 (e.g. 25).
        num_history_frames: int = 25,
        num_pred_frames: int = 16,
        history_frame_stride: int = 3,
        fps: float = 15.0,
        domain: str = "gripperhead",
        viewpoint: str = "third_person_view",
        use_wrist: bool = False,
        # --- multi-camera tiling (see view_tiling.py) ---
        # "strip" | "grid" | "hero" | "hero_wrist" tiles the third-person cameras (<main>, <main>_1, ...) and the
        # wrist camera into ONE frame per timestep. "none" = the single-view / use_wrist path.
        multiview_layout: str = "strip",
        multiview_cell_size: int = 512,         # unit-cell WIDTH in px (a hero's big top view is 2x2 cells)
        multiview_cell_aspect: str = "4x3",     # 1:1 | 4:3 (w:h; also "square" / "4x3"); each view is cropped to it
        # Where the WRIST camera's crop window sits when its slot is wider than the source (a 512x512 wrist in a
        # 4:3 cell loses 128 rows): 0 = keep the top, 0.5 = center, 1 = keep the bottom. The gripper sits at the
        # bottom of every wrist camera, so bottom is the default. Third-person views and side crops (a too-wide
        # source) stay centered.
        multiview_wrist_crop_y: float = 1.0,
        # Crop-anchor augmentation, training only: every sample draws, independently per CAMERA, an anchor
        # ~ U[lo, hi] from the third-person or the wrist range, and that camera's calibration / history /
        # current+future all use it. It replaces the fixed anchors above (0.5 / multiview_wrist_crop_y), which eval
        # keeps. Only a view that loses rows moves (a 512x512 camera in a 4:3 cell); side crops stay centered.
        # Third-person (0.3, 0.65): 0.85 cuts a top-of-frame gripper and 0.15 the near-table objects at the bottom.
        multiview_random_crop_y: bool = True,
        multiview_crop_y_range_third_person: Sequence[float] = (0.3, 0.65),
        multiview_crop_y_range_wrist: Sequence[float] = (0.5, 1.0),
        # Slot placement, training only (eval is always canonical "fixed"):
        #   fixed        -- canonical order: <main>, <main>_1, ..., wrist in the last slot;
        #   third_person -- wrist stays in the last slot, third-person cameras take random other slots;
        #   all          -- every camera, wrist included, takes a random slot.
        multiview_shuffle: str = "third_person",
        multiview_max_third_person: int = 2,    # third-person cameras shown (random subset if more exist)
        # Per-sample view dropout, training only: P(exactly 1) / P(exactly 2) shown views are blacked out
        # for the WHOLE sample (calibration + history + current+future). Never drops every view.
        multiview_p_drop1: float = 0.1,
        multiview_p_drop2: float = 0.05,
        gripper_open_threshold: float = 0.6,
        is_train: bool = True,
        # --- task mode ---
        # "forward_dynamics" (default): past video + future actions -> generate future video (the
        #   pretraining recipe; actions are CLEAN conditioning, future video latents are the target).
        # "inverse_dynamics": observe ALL video frames -> predict the current+future action (video is
        #   CLEAN conditioning, the action tokens are the noised prediction target).
        # "joint": per-sample coin-flip between the two (prob ``joint_p_inverse`` of inverse) — each
        #   sample is forward OR inverse, never both in one sample. Mixed-mode batches are fine: the
        #   packer/noiser/loss act per-sample via each item's condition_mask (forward action tokens
        #   stay clean + unsupervised; inverse action tokens are noised + supervised).
        # All three are instruction-free pretraining modes -> every sample gets NEUTRAL_CAPTION_SEED
        # (see ``force_neutral_caption``).
        # The chosen mode is written into the sample's "mode" field; ActionTransformPipeline turns it
        # into the SequencePlan (transforms.build_sequence_plan_from_mode: which tokens condition vs
        # generate). Model, action heads and loss are shared across modes.
        task_mode: str = _MODE,
        joint_p_inverse: float = 0.5,  # task_mode="joint": P(a sample is inverse_dynamics); rest forward
        # --- action delta convention (abs gripper poses -> per-step action) ---
        # backward_framewise: T_i^-1 T_{i+1} (tiny per-frame deltas; the shipped recipe)
        # backward_anchored:  T_0^-1 T_{i+1} (everything relative to the current frame)
        action_pose_convention: str = "backward_framewise",
        # --- action representation scale: make each entry O(1) and centered via units/format.
        # euler_xyz + action_rotation_scale=57.2958 (rad->deg) + action_translation_scale=100
        # (m->cm) => 7D [Δpos_cm(3), Δeuler_deg(3), gripper(1)]. rot6d/1.0/1.0 gives the raw 10D
        # rot6d-delta form instead. ---
        action_rotation_format: str = "euler_xyz",
        action_translation_scale: float = 100.0,
        action_rotation_scale: float = 57.2958,
        # --- calibration segments. When on, each sample emits a LIST of vision+action items:
        # [calib_seg x K | history | current+future], each a SEPARATELY VAE-encoded conditioning
        # item with its own paired action block. Needs a sibling ``calibration/`` dir per episode. ---
        use_calibration: bool = True,
        calib_num_segments: int = 12,         # 12 (both signs per DoF) or 6 (efficient, one per DoF)
        calib_seg_len: int = 5,               # frames per calib segment (1+4n or 4n)
        calib_frame_interval: int = 3,        # subsample stride on the raw calib clip before detection
        calib_dirname: str = "calibration",
        # Select every efficient (6-segment) calib slot on the BODY-FRAME action so it is a POSITIVE
        # sweep of its DoF. Must match the setting the checkpoint was trained with. No effect in
        # 12-segment mode; incompatible with action_source="command" in 6-segment mode.
        calib_positive_body_actions: bool = False,
        p_include_history: float = 0.75,       # prob to include real history WHEN calib is present (calib-null forces history)
        p_include_calibration: float = 0.9,    # prob to include real calibration (else black null-placeholder + drop flag)
        # --- variable-length history/future sampling ---
        history_min_frames: int = 9,           # min REAL history frames when calib is null/dropped (0 when calib present)
        future_min_frames: int = 5,            # min REAL future frames to sample (rest last-frame-padded)
        # --- null action for classifier-free guidance (training only) ---
        p_null_action: float = 0.1,
        # --- contact-biased sampling (read from contacts.json) ---
        contact_bias_prob: float = 0.5,
        contact_filename: str = "contacts.json",
        # --- axis (pose-basis) augmentation; training only. One transform per sample, applied
        # consistently across calib / history / current+future poses. ---
        axis_aug_enabled: bool = True,
        axis_aug_mode: str = "all",  # all | swap_only | flip_only | scale_only | none
        p_pose_axis_aug: float = 0.9,
        axis_scale_min: float = 0.7,
        axis_scale_max: float = 1.5,
        # --- photometric augmentation (training only): one brightness / contrast / saturation / noise draw per
        # sample, applied to every item (and, with multi-camera tiling, to every camera tile) ---
        photometric_aug_enabled: bool = True,
        # --- episode discovery ---
        episodes_cache_path: Optional[str] = None,
        include_counterfactual: bool = True,
        # Scripted-divergence counterfactuals: pin the window anchor to the metadata breakpoint.
        cf_breakpoint_anchor: bool = True,
        include_perturb: bool = True,
        dataset_multiplier: int = 1000,
        seed: int = 0,
        # --- history-video/action masking ---
        # With prob p_mask_history (training + multi-item path only), draw a recent contiguous run of the
        # TARGET modality's REAL history tokens and emit a per-sample override so the packer moves them out
        # of conditioning (they get noised + predicted): forward_dynamics => history VIDEO latents,
        # inverse_dynamics => history ACTION steps. Uses the known real-history count k_hist. 0.0 => no
        # override emitted.
        p_mask_history: float = 0.0,
        # --- action source ---
        # "command": every action block is the rollout's native controller command in the robot base frame, unit-
        # converted to [cm (3), euler_xyz deg (3), gripper_open] (command_actions.py): physical_state.npz rows (sim),
        # else pose-derived pseudo-commands from the realized poses. Requires euler_xyz + translation scale 100 +
        # rotation scale 57.2958 (the units it emits) and the framewise convention. Axis augmentation conjugates the
        # commands instead of relabeling the poses. "pose": the realized body-frame pose deltas.
        action_source: str = "command",
    ) -> None:
        super().__init__()
        # Accept a list, or a single (comma-separated) string for env interpolation.
        if isinstance(roots, str):
            self.roots = [r.strip() for r in roots.split(",") if r.strip()]
        else:
            self.roots = list(roots)
        self.num_history_frames = int(num_history_frames)
        self.num_pred_frames = int(num_pred_frames)
        self.clip_len = self.num_history_frames + self.num_pred_frames
        # Cosmos VAE temporal compression is 4 -> clip length must be 4n+1.
        if (self.clip_len - 1) % 4 != 0:
            raise ValueError(
                f"num_history_frames+num_pred_frames must be 4n+1 (Cosmos VAE temporal compression), "
                f"got {self.clip_len} ({self.num_history_frames}+{self.num_pred_frames})."
            )
        # History is sampled SPARSELY (every `history_frame_stride` real frames) while the
        # prediction stays dense (stride 1): the clip is still `clip_len` sampled frames, but
        # the history covers a longer real-frame span. The real-frame span the window needs is
        # (H-1)*stride (sparse history, ending at the anchor) + num_pred_frames (dense future).
        self.history_frame_stride = max(1, int(history_frame_stride))
        # Variable-length sampling: each sample draws k_hist / k_fut REAL frames
        # (>= these minimums) and last-frame-pads the rest, so each VAE item length stays FIXED (H, P+1).
        self.history_min_frames = max(0, min(int(history_min_frames), self.num_history_frames))
        self.future_min_frames = max(1, min(int(future_min_frames), self.num_pred_frames))
        if self.num_history_frames > 1:
            # History is a SEPARATE item: up to H sparse frames (stride S, entirely BEFORE current) +
            # a current+future item (1 current + up to P future). The ENCODED item length is fixed
            # (H=4n+1 -> e.g. 25->7 latents; P+1=4n+1 -> 17->5 latents); a short real sweep is
            # last-frame-padded to that length, so VAE encode_exact_durations are unchanged.
            if (self.num_history_frames - 1) % 4 != 0:
                raise ValueError(f"num_history_frames must be 1 or 4n+1 (e.g. 9), got {self.num_history_frames}")
            if self.num_pred_frames % 4 != 0:
                raise ValueError(f"num_history_frames>1 requires num_pred_frames=4n (so current+future=P+1 is 4n+1), got {self.num_pred_frames}")
            # An episode needs only the MINIMUM window (min-history sparse frames + min-future); anything
            # shorter than the full sweep is last-frame-padded (clamped at sample time).
            self.min_frames = self.history_min_frames * self.history_frame_stride + self.future_min_frames + 1
        else:
            # plain current+future: [current] + at least future_min_frames dense future.
            self.min_frames = self.future_min_frames + 1
        self.fps = float(fps)
        self.domain = domain
        self.domain_id = get_domain_id(domain)
        self.use_wrist = bool(use_wrist)
        if view_tiling.parse_layout(multiview_layout) != "none" and self.use_wrist:
            raise ValueError("multiview_layout already tiles the wrist camera; do not also set use_wrist")
        self._init_multiview_geometry(
            layout=multiview_layout,
            cell_size=multiview_cell_size,
            cell_aspect=multiview_cell_aspect,
            wrist_crop_y=multiview_wrist_crop_y,
            random_crop_y=multiview_random_crop_y,
            crop_y_range_third_person=multiview_crop_y_range_third_person,
            crop_y_range_wrist=multiview_crop_y_range_wrist,
            shuffle=multiview_shuffle,
            max_third_person=multiview_max_third_person,
            p_drop1=multiview_p_drop1,
            p_drop2=multiview_p_drop2,
        )
        if self.multiview_layout != "none" and viewpoint != "concat_view":
            log.info(f"[GripperheadFDMDataset] multiview_layout={self.multiview_layout}: overriding "
                     f"viewpoint {viewpoint!r} -> 'concat_view'")
            viewpoint = "concat_view"
        # ``use_wrist`` stitches [main | wrist] side-by-side into one 2:1 frame, so the
        # emitted video is no longer a single third-person view. Report it as
        # ``concat_view`` so the prompt says "concatenated views from multiple camera
        # perspectives" instead of falsely claiming a plain third-person framing.
        if self.use_wrist and viewpoint != "concat_view":
            log.info(
                f"[GripperheadFDMDataset] use_wrist=True: overriding viewpoint {viewpoint!r} -> 'concat_view' "
                "(video is a [main | wrist] side-by-side stitch)"
            )
            viewpoint = "concat_view"
        self.viewpoint = viewpoint
        # Calibration segments (see class docstring / calib_segments.py).
        self.use_calibration = bool(use_calibration)
        self.calib_num_segments = int(calib_num_segments)
        self.calib_efficient = self.calib_num_segments == 6
        self.calib_seg_len = int(calib_seg_len)
        self.calib_frame_interval = max(1, int(calib_frame_interval))
        self.calib_positive_body_actions = bool(calib_positive_body_actions)
        self.calib_dirname = str(calib_dirname)
        # float() FIRST: these can arrive as env-interpolated strings (e.g. "1.0") from the config,
        # and max(0.0, "1.0") would raise TypeError('>' not supported between str and float).
        self.p_include_history = min(1.0, max(0.0, float(p_include_history)))
        self.p_include_calibration = min(1.0, max(0.0, float(p_include_calibration)))
        if self.use_calibration and self.calib_num_segments not in (6, 12):
            raise ValueError(f"calib_num_segments must be 6 or 12, got {self.calib_num_segments}")
        self.gripper_open_threshold = float(gripper_open_threshold)
        self.is_train = bool(is_train)
        self.action_pose_convention = str(action_pose_convention).strip()
        self.action_rotation_format = str(action_rotation_format).strip()
        self.action_translation_scale = float(action_translation_scale)
        self.action_rotation_scale = float(action_rotation_scale)
        if self.action_rotation_format not in ("rot6d", "euler_xyz", "quat_xyzw", "axisangle", "rot9d"):
            raise ValueError(
                f"action_rotation_format must be rot6d/euler_xyz/quat_xyzw/axisangle/rot9d, "
                f"got {self.action_rotation_format!r}"
            )
        if self.action_pose_convention not in ("backward_framewise", "backward_anchored"):
            raise ValueError(
                f"action_pose_convention must be one of backward_framewise/backward_anchored, "
                f"got {self.action_pose_convention!r}"
            )
        self.p_null_action = float(min(1.0, max(0.0, float(p_null_action))))

        self.contact_bias_prob = float(min(1.0, max(0.0, float(contact_bias_prob))))
        self.contact_filename = contact_filename
        self._contact_cache: dict[str, list[int]] = {}
        self._caption_cache: dict[str, str] = {}

        self.axis_aug_enabled = bool(axis_aug_enabled)
        self.axis_aug_mode = str(axis_aug_mode).lower().replace("-", "_")
        self.p_pose_axis_aug = float(min(1.0, max(0.0, float(p_pose_axis_aug))))
        self.axis_scale_min = float(axis_scale_min)
        self.axis_scale_max = float(axis_scale_max)

        self._init_action_source(action_source)

        self.photometric_aug_enabled = bool(photometric_aug_enabled)
        # Photometric-jitter knobs (probability and magnitude of each effect). Magnitudes are defined in the
        # NORMALIZED [-1,1] pixel space, so _maybe_photometric converts.
        self.p_brightness = 0.1
        self.max_brightness_delta = 0.1
        self.p_contrast = 0.1
        self.max_contrast_factor_delta = 0.2
        self.p_saturation = 0.1
        self.max_saturation_factor_delta = 0.2
        self.p_gaussian_noise = 0.1
        self.gaussian_noise_std = 0.03
        # Per-SAMPLE jitter parameters, drawn once in _sample_photometric and reused by every item
        # (calibration / history / current+future) so the whole sample shares one appearance shift.
        self._cur_photo: Optional[dict] = None

        # Task mode (forward_dynamics | inverse_dynamics | joint). "joint" flips a per-sample coin
        # between forward and inverse (prob joint_p_inverse); forward/inverse are fixed per run.
        # Only the emitted "mode" (-> SequencePlan) changes; model, heads and loss are shared.
        self.task_mode = str(task_mode).strip().lower()
        if self.task_mode not in ("forward_dynamics", "inverse_dynamics", "joint"):
            raise ValueError(
                f"task_mode must be 'forward_dynamics', 'inverse_dynamics' or 'joint', got {task_mode!r}"
            )
        # Instruction-free pretraining: every sample gets NEUTRAL_CAPTION_SEED and a real ``lang`` is never
        # resolved; a subclass that must keep real task language opts out via ``_ALLOW_NEUTRAL_CAPTION``.
        self.force_neutral_caption = self._ALLOW_NEUTRAL_CAPTION

        self.joint_p_inverse = float(min(1.0, max(0.0, float(joint_p_inverse))))
        # Modes whose ACTION is a prediction target (not clean conditioning): inverse (always) and
        # joint (on its per-sample inverse draws). Forward's action is always clean conditioning.
        _predicts_action = self.task_mode in ("inverse_dynamics", "joint")
        if self.task_mode == "inverse_dynamics" and self.p_null_action > 0:
            # Pure inverse: the ACTION is the prediction target, so the action-CFG null (zeroes the
            # pose delta + gripper=-1 sentinel) would corrupt the regression target — force it off.
            # (In joint, p_null_action is KEPT but applied ONLY to the per-sample forward draws; see
            # _load_sample.)
            log.info(
                f"[GripperheadFDMDataset] {self.task_mode}: forcing p_null_action=0 "
                "(action is the prediction target, not conditioning)"
            )
            self.p_null_action = 0.0
        if _predicts_action and self.axis_aug_enabled and self.p_pose_axis_aug > 0 and not self.use_calibration:
            # Pose axis-aug relabels the action's coordinate frame WITHOUT changing the input video, so
            # for inverse samples, without calibration (relabeled consistently AND observable), identical
            # observations map to randomly-different action targets -> an ill-posed target. Warn loudly.
            log.warning(
                "[GripperheadFDMDataset] inverse-dynamics samples + pose axis-aug WITHOUT calibration "
                "are ill-posed (axis-aug perturbs the TARGET action frame but not the observed video). "
                "Set gripperhead.p_pose_axis_aug=0 or enable gripperhead.use_calibration."
            )

        self.include_counterfactual = bool(include_counterfactual)
        self.cf_breakpoint_anchor = bool(cf_breakpoint_anchor)
        self._cf_bp_cache: dict[str, Optional[int]] = {}   # leaf -> breakpoint frame idx | None
        self.include_perturb = bool(include_perturb)
        self.seed = int(seed)
        self.rng = random.Random(seed)
        self._seeded = False  # per-(rank, worker) RNG reseed happens lazily on first __getitem__
        self.dataset_multiplier = max(1, int(dataset_multiplier))

        self._to_tensor = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])  # uint8 HWC -> CHW [0,1]
        self._spec = build_action_spec(Pos(), Rot(self.action_rotation_format), Gripper())

        self.episodes = self._discover_episodes(episodes_cache_path)
        if len(self.episodes) == 0:
            raise RuntimeError(f"No episodes discovered under roots={self.roots}")
        log.info(f"[GripperheadFDMDataset] {len(self.episodes)} episodes | clip={self.clip_len} "
                 f"(hist {self.num_history_frames}@stride{self.history_frame_stride} + pred {self.num_pred_frames}, "
                 f"span {self.min_frames}) | domain={self.domain}({self.domain_id}) "
                 f"| train={self.is_train} use_wrist={self.use_wrist} "
                 f"contact_bias={self.contact_bias_prob} p_null_action={self.p_null_action} "
                 f"action_source={self.action_source}")
        if self.multiview_layout != "none":
            log.info(f"[GripperheadFDMDataset] multiview: layout={self.multiview_layout} "
                     f"slots={self._mv_num_slots} canvas={self._mv_canvas_wh[0]}x{self._mv_canvas_wh[1]} (WxH) "
                     f"cell_aspect={self.multiview_cell_aspect[0]}:{self.multiview_cell_aspect[1]} "
                     f"wrist_crop_y={self.multiview_wrist_crop_y} "
                     f"random_crop_y={self.multiview_random_crop_y and self.is_train} "
                     f"(third_person {list(self.multiview_crop_y_range_third_person)}, "
                     f"wrist {list(self.multiview_crop_y_range_wrist)}) "
                     f"shuffle={self.multiview_shuffle} max_third_person={self.multiview_max_third_person} "
                     f"p_drop1={self.multiview_p_drop1} p_drop2={self.multiview_p_drop2}")

        # Rank sharding. RankPartitionedDataLoader sets shard_rank / shard_world_size (forwarded through
        # the ActionSFTDataset wrapper) so each rank reads a disjoint ~1/world_size of the episodes instead
        # of all of them. _current_episodes() reshards lazily when they change.
        self.shard_rank = 0
        self.shard_world_size = 1
        self.shard_id = 0
        self._shard_key: Optional[tuple[int, int]] = None
        self._sharded_episodes = self.episodes

        # History-video/action masking probability. 0.0 => OFF: no RNG is consumed and no override is
        # emitted. See _load_sample_multiitem.
        self.p_mask_history = float(min(1.0, max(0.0, float(p_mask_history))))

    # ------------------------------------------------------------------ discovery
    def _resolve_rgb(self, leaf: str, candidates: tuple[str, ...]) -> Optional[str]:
        for name in candidates:
            p = os.path.join(leaf, name, "video.mp4")
            if os.path.isfile(p):
                return p
        return None

    def _is_valid_leaf(self, leaf: str) -> bool:
        return self._resolve_rgb(leaf, _RGB_CANDIDATES) is not None and os.path.isfile(os.path.join(leaf, "pose.pkl"))

    def _discover_episodes(self, cache_path: Optional[str]) -> list[dict[str, Any]]:
        # 1) explicit cache file
        if cache_path and os.path.isfile(cache_path):
            with open(cache_path) as f:
                raw = json.load(f)
            eps = [e for e in raw if self._keep_episode(e.get("episode", "expert"))]
            return [e for e in eps if self._is_valid_leaf(e["path"])]
        # 2) per-root cache, else recursive walk (and write a cache)
        episodes: list[dict[str, Any]] = []
        for root in self.roots:
            rc = os.path.join(root, "episodes_cache.json")
            if os.path.isfile(rc):
                with open(rc) as f:
                    raw = json.load(f)
                episodes += [e for e in raw if self._keep_episode(e.get("episode", "expert")) and self._is_valid_leaf(e["path"])]
                continue
            # The cache lists every candidate leaf, whatever the include_* flags, so later runs can filter it.
            found: list[dict[str, Any]] = []
            for dirpath, _dirnames, _files in os.walk(root):
                base = os.path.basename(dirpath)
                if base != "expert" and not base.startswith(("counterfactual", "perturb")):
                    continue
                if self._is_valid_leaf(dirpath):
                    found.append({"path": dirpath, "episode": base})
            found.sort(key=lambda e: e["path"])
            try:
                with open(rc, "w") as f:
                    json.dump(found, f)
            except OSError:
                pass
            episodes += [e for e in found if self._keep_episode(e["episode"])]
        episodes.sort(key=lambda e: e["path"])
        return episodes

    def _keep_episode(self, episode_name: str) -> bool:
        if episode_name == "expert":
            return True
        if self.include_counterfactual and episode_name.startswith("counterfactual"):
            return True
        # RLBench names its non-expert rollouts ``perturb_*`` (robosuite uses ``counterfactual_*``); both
        # are kept unless ``include_perturb`` / ``include_counterfactual`` is off.
        if self.include_perturb and episode_name.startswith("perturb"):
            return True
        return False

    # ------------------------------------------------------------------ pose / action
    def _load_pose(self, leaf: str) -> tuple[np.ndarray, np.ndarray]:
        """Load + validate gripper poses. Raises (-> sample skipped) on any
        malformed pose so a single bad episode never crashes the run."""
        pkl_path = os.path.join(leaf, "pose.pkl")
        if not os.path.isfile(pkl_path):
            raise FileNotFoundError(f"pose.pkl not found: {leaf}")
        with open(pkl_path, "rb") as f:
            d = pickle.load(f)
        if "gripper_matrix" not in d:
            raise KeyError(f"pose.pkl missing 'gripper_matrix': {leaf}")
        mats = np.asarray(d["gripper_matrix"], dtype=np.float32)  # (T,4,4)
        gopen = np.asarray(d.get("gripper_open", np.ones(len(mats))), dtype=np.float32)  # (T,)
        if mats.ndim != 3 or mats.shape[1:] != (4, 4):
            raise ValueError(f"gripper_matrix has invalid shape {mats.shape}: {leaf}")
        if len(mats) != len(gopen):
            raise ValueError(f"gripper_matrix/gripper_open length mismatch ({len(mats)} vs {len(gopen)}): {leaf}")
        if not np.isfinite(mats).all():
            raise ValueError(f"non-finite gripper_matrix: {leaf}")
        gopen = (gopen > self.gripper_open_threshold).astype(np.float32)  # 1=open, 0=closed
        return mats, gopen

    def _sample_axis_transform(self) -> np.ndarray:
        """3x3 right-handed basis change S (det=+1) per `axis_aug_mode`."""
        mode = self.axis_aug_mode
        if mode in ("all", "both", "swap_and_flip", "swap_flip"):
            axes = [0, 1, 2]
            self.rng.shuffle(axes)
            signs = [(-1.0 if self.rng.random() < 0.5 else 1.0) for _ in range(2)]
            inv = sum(1 for i in range(3) for j in range(i + 1, 3) if axes[i] > axes[j])
            parity = -1.0 if inv % 2 else 1.0
            signs.append(parity / (signs[0] * signs[1]))
            S = np.zeros((3, 3), np.float32)
            for j, ax in enumerate(axes):
                S[ax, j] = signs[j]
            return S
        if mode in ("swap_only", "swap"):
            perms = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
            axes = perms[self.rng.randint(0, 2)]
            S = np.zeros((3, 3), np.float32)
            for j, ax in enumerate(axes):
                S[ax, j] = 1.0
            return S
        if mode in ("flip_only", "flip"):
            s1 = -1.0 if self.rng.random() < 0.5 else 1.0
            s2 = -1.0 if self.rng.random() < 0.5 else 1.0
            return np.diag(np.array([s1, s2, 1.0 / (s1 * s2)], np.float32))
        return np.eye(3, dtype=np.float32)

    def _sample_axis_st(self) -> Optional[tuple[np.ndarray, float]]:
        """Sample ONE axis-augmentation transform (body-frame relabel S, translation-scale s) for a
        sample, or None to skip. Drawn once per sample so every item (calibration / history /
        current+future) shares the SAME relabel — calibration only teaches the axis convention if the
        episode's actions are remapped the same way. Applied via _apply_axis_st as a RIGHT-multiply
        (R@S) so it SURVIVES the body-frame action delta (a LEFT/world-basis change would cancel to a
        no-op). Disabled at eval (``is_train=False``)."""
        if not self.is_train or not self.axis_aug_enabled or self.rng.random() >= self.p_pose_axis_aug:
            return None
        S = self._sample_axis_transform() if self.axis_aug_mode != "scale_only" else np.eye(3, np.float32)
        s = self.rng.uniform(self.axis_scale_min, self.axis_scale_max)
        return S, s

    @staticmethod
    def _apply_axis_st(poses_abs: np.ndarray, S: np.ndarray, s: float) -> np.ndarray:
        """Apply a BODY-frame axis relabel (RIGHT-multiply R@S, det S=+1) + scalar translation scale s
        to an abs-pose trajectory.

        RIGHT-multiply is deliberate (``einsum('tij,jk->tik', R, S)`` + ``t*scale``):
        the action is a body-frame relative delta ``T_i^-1 T_{i+1}``, which is INVARIANT to a world-frame
        (LEFT) basis change ``S@R`` -- ``(S R_i)^T (S R_{i+1}) = R_i^T R_{i+1}`` -- so left-multiplying makes
        axis-aug a silent NO-OP (only the scalar ``s`` survives). Right-multiplying instead conjugates the
        delta -- rotation ``-> S^T (R_i^T R_{i+1}) S``, translation ``-> s S^T (t_{i+1}-t_i)`` -- so the action
        axes are genuinely relabeled and the model must read the (identically-relabeled) calibration to decode
        the frame. Translation gets only the scalar ``s``; the per-step delta picks up ``S^T`` via the rotation."""
        out = poses_abs.copy()
        out[:, :3, :3] = poses_abs[:, :3, :3] @ S[None]      # R' = R @ S (body-frame relabel; survives the delta as S^T D S)
        out[:, :3, 3] = s * poses_abs[:, :3, 3]               # translation: scalar scale only (S enters the delta via R@S)
        return out

    def _maybe_axis_augment(self, poses_abs: np.ndarray) -> np.ndarray:
        """Single-clip path: sample + apply a per-call axis augmentation (or return unchanged)."""
        st = self._sample_axis_st()
        return poses_abs if st is None else self._apply_axis_st(poses_abs, *st)

    def _build_action(self, mats: np.ndarray, gopen: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """abs gripper poses -> per-step delta action [Δpos, Δrot, gripper].

        Scale is carried by ``action_rotation_format`` + ``action_translation_scale`` /
        ``action_rotation_scale`` (the shipped recipe: euler_xyz + cm + degrees => 7D), so no
        per-dim normalization table is involved."""
        mats = self._maybe_axis_augment(mats)
        poses_rel = pose_abs_to_rel(
            mats, rotation_format=self.action_rotation_format,
            pose_convention=self.action_pose_convention,
            translation_scale=self.action_translation_scale, rotation_scale=self.action_rotation_scale,
        )  # (L-1, 3+rot_dim)
        gripper = gopen[1:].reshape(-1, 1)  # (L-1, 1) gripper at the target frame of each framewise delta
        action = np.concatenate([poses_rel, gripper], axis=-1).astype(np.float32)  # (L-1, 3+rot_dim+1)
        initial_pose = torch.from_numpy(mats[0].copy()).float()
        return torch.from_numpy(action).float(), initial_pose

    # ------------------------------------------------------------------ action source
    def _init_action_source(self, source: Any) -> None:
        """Validate + store ``action_source``. ``pose`` returns before anything else is checked."""
        self.action_source = parse_action_source(source)
        if self.action_source == "pose":
            return
        # The command converter emits fixed units; every knob that would reinterpret them must be at its neutral value.
        problems = []
        if self.action_rotation_format != "euler_xyz":
            problems.append(f"action_rotation_format={self.action_rotation_format!r} (must be euler_xyz)")
        if abs(self.action_translation_scale - 100.0) > 1e-6 or abs(self.action_rotation_scale - 180.0 / math.pi) > 1e-3:
            problems.append(f"action_translation_scale={self.action_translation_scale} / action_rotation_scale="
                            f"{self.action_rotation_scale} (must be 100 / 57.2958: commands are emitted in cm / deg)")
        if self.action_pose_convention != "backward_framewise":
            problems.append(f"action_pose_convention={self.action_pose_convention!r} (must be backward_framewise: a "
                            "command is a per-step delta)")
        if self.use_calibration and self.calib_efficient and self.calib_positive_body_actions:
            problems.append("calib_positive_body_actions=True (defined on body-frame pose actions)")
        if problems:
            raise ValueError("action_source='command' is incompatible with: " + "; ".join(problems))
        self._action_source_counts: Counter = Counter()
        log.info("[GripperheadFDMDataset] action_source=command: physical_state.npz commands (sim) | pose-derived "
                 f"pseudo-commands otherwise (trans x{command_actions.POSE_FALLBACK_TRANS_GAIN:g}, rot "
                 f"x{command_actions.POSE_FALLBACK_ROT_GAIN:g}, clipped) | units cm / euler_xyz deg, base frame")

    @staticmethod
    def _rollout_metadata(leaf: str) -> dict:
        """The leaf's ``metadata.json`` as a dict ({} when absent / unreadable)."""
        try:
            with open(os.path.join(leaf, "metadata.json"), encoding="utf-8") as f:
                md = json.load(f)
            return md if isinstance(md, dict) else {}
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _command_rollout_kind(leaf: str, metadata: Optional[dict] = None) -> str:
        """Alignment kind of a sim rollout leaf. Only metadata ``episode_type == "expert_replay"`` (a state replay:
        frame t recorded BEFORE command t) is the expert; every other rollout steps its commands (frame t recorded
        AFTER command t). Without that metadata the rollout dir name decides (expert / calibration / counterfactual_*
        / perturb_* / anything else = an action rollout)."""
        md = GripperheadFDMDataset._rollout_metadata(leaf) if metadata is None else metadata
        episode_type = md.get("episode_type")
        if episode_type == "expert_replay":
            return "expert"
        if episode_type == "counterfactual":
            return "counterfactual"
        return command_actions.rollout_kind(os.path.basename(os.path.normpath(leaf)), strict=False)

    def _load_commands(self, leaf: str, total: int, gopen: np.ndarray) -> Optional[LeafCommands]:
        """The rollout's native commands (``action_source=command``), or None -> the pose-derived pseudo-commands.

        ``<leaf>/physical_state.npz`` ``action`` (layout by registry split / width, strict base/torso guard), the kind
        from the metadata (``_command_rollout_kind``). Rows must equal ``total`` (the pose / video frame count), else
        this raises and the sample is skipped; so does a rollout saved at a frame stride other than 1. Leading
        gripper holds and expert frame-0 pads take the frame-0 pose state ``gopen[0]``."""
        initial_open = float(gopen[0]) if len(gopen) else 1.0
        ps = os.path.join(leaf, "physical_state.npz")
        if not os.path.isfile(ps):
            return None
        md = self._rollout_metadata(leaf)
        stride = md.get("stride", 1)
        try:
            strided = stride is not None and int(stride) != 1
        except (TypeError, ValueError):
            strided = True
        if strided:  # one command row per SAVED frame would then be one of `stride` commands between frames
            raise ValueError(f"rollout saved at stride {stride!r}: its command rows do not describe frame-to-frame "
                             f"motion: {leaf}")
        kind = self._command_rollout_kind(leaf, md)
        steps = sim_command_steps(ps, total, initial_open)
        return LeafCommands(steps, kind, initial_open, "sim")

    def _sample_actions(self, leaf: str, mats: np.ndarray, gopen: np.ndarray, total: int,
                        axis_st: Optional[tuple[np.ndarray, float]]):
        """ONE action source for the whole sample (history, current+future, single-item clip), with the sample's axis
        augmentation ``axis_st`` applied once. ``.item(frames)`` -> the item's (L-1, D) block and ``.mats`` -> the
        poses for ``initial_pose``.

        pose: body-frame relabel ``R @ S`` of the poses, ``_action_from_poses``.
        command: the leaf's commands (``_load_commands``) or, without any, the pose-derived pseudo-commands; the
        augmentation conjugates the command vectors (``command_actions.conjugate_steps``); ``.mats`` stays raw."""
        if self.action_source == "pose":
            if axis_st is not None:
                mats = self._apply_axis_st(mats, *axis_st)
            return _PoseItemActions(self, mats, gopen)
        cmds = self._load_commands(leaf, total, gopen)
        if cmds is None:
            steps = command_actions.pose_fallback_steps(mats, gopen, open_threshold=self.gripper_open_threshold)
            cmds = LeafCommands(steps, "expert", float(gopen[0]) if len(gopen) else 1.0, "fallback")
        steps = cmds.steps if axis_st is None else command_actions.conjugate_steps(cmds.steps, *axis_st)
        self._count_action_source(cmds.source)
        return _CommandItemActions(steps, cmds.kind, cmds.initial_open, mats, cmds.source)

    _SRC_LOG_AT = (100, 1000)   # worker-0 sample counts of the first source-stats lines; then every _SRC_LOG_EVERY
    _SRC_LOG_EVERY = 5000
    _src_log_worker: Optional[tuple] = None   # (pid, worker id) of the source-stats logger check

    def _count_action_source(self, source: str) -> None:
        """Per-worker counts of where the actions came from: episode sources sim / fallback, calibration sources
        calib_command / calib_fallback. Shard rank 0, worker 0 logs them now and then."""
        counts = getattr(self, "_action_source_counts", None)
        if counts is None:
            counts = self._action_source_counts = Counter()
        counts[source] += 1
        if source.startswith("calib_"):
            return
        n = sum(v for k, v in counts.items() if not k.startswith("calib_"))
        if n in self._SRC_LOG_AT or n % self._SRC_LOG_EVERY == 0:
            pid = os.getpid()
            if self._src_log_worker is None or self._src_log_worker[0] != pid:
                from torch.utils.data import get_worker_info
                wi = get_worker_info()
                self._src_log_worker = (pid, wi.id if wi is not None else 0)
            if int(getattr(self, "shard_rank", 0)) == 0 and self._src_log_worker[1] == 0:
                log.info(f"[GripperheadFDMDataset] action sources (rank 0, worker 0, {n} samples): "
                         f"{dict(sorted(counts.items()))}", rank0_only=False)

    # ------------------------------------------------------------------ frames
    @staticmethod
    def _read_video(video_path: str) -> np.ndarray:
        # Decode the whole (short) clip ONCE. Prefer the in-process **PyAV**
        # backend: imageio's default ffmpeg plugin spawns a subprocess per read
        # and intermittently fails with "Could not load meta information" under
        # sustained multi-worker concurrency. PyAV decodes in-process (no
        # subprocess) and is robust under load; fall back to the ffmpeg plugin
        # per-file if needed.
        _restore_ffmpeg_log_callback()
        try:
            return iio.imread(video_path, plugin="pyav")  # (T,H,W,C) uint8
        except Exception as e:
            _warn_pyav_fallback(video_path, e)
            return iio.imread(video_path)

    def _frames_to_tensor(self, frames_all: np.ndarray, indices: list[int]) -> torch.Tensor:
        n = len(frames_all)
        out = [self._to_tensor(Image.fromarray(frames_all[max(0, min(int(i), n - 1))])) for i in indices]
        return torch.stack(out, dim=0)  # (T,C,H,W) [0,1]

    def _center_square_crop(self, video: torch.Tensor) -> torch.Tensor:
        _, _, h, w = video.shape
        if h == w:
            return video
        m = min(h, w)
        top, left = (h - m) // 2, (w - m) // 2
        return video[:, :, top:top + m, left:left + m]

    def _sample_photometric(self) -> None:
        """Draw ONE photometric-jitter parameter set for this sample (or None to skip).

        Called once per __getitem__ BEFORE any item is built, so calibration / history /
        current+future all receive the SAME brightness/contrast/saturation shift — the appearance
        change must be a property of the sample, not of the item, or the model could tell the
        conditioning items apart from the target by their tint. Gaussian noise keeps a per-item
        (per camera tile) draw: randn_like is re-sampled for every call."""
        self._cur_photo = None
        if not self.is_train or not self.photometric_aug_enabled:
            return
        r = self.rng
        self._cur_photo = {
            # each effect fires independently with its own probability
            "brightness": ((2.0 * r.random() - 1.0) * self.max_brightness_delta
                           if r.random() < self.p_brightness else None),
            "contrast": (1.0 + (2.0 * r.random() - 1.0) * self.max_contrast_factor_delta
                         if r.random() < self.p_contrast else None),
            "saturation": (1.0 + (2.0 * r.random() - 1.0) * self.max_saturation_factor_delta
                           if r.random() < self.p_saturation else None),
            "noise": self.gaussian_noise_std if r.random() < self.p_gaussian_noise else None,
        }

    def _maybe_photometric(self, video: torch.Tensor) -> torch.Tensor:
        """Apply this sample's photometric jitter to an RGB clip in [0,1] -> (L,C,H,W) in [0,1].

        Brightness shift, contrast about the clip mean, saturation blend against luma, then gaussian
        noise, all in the NORMALIZED [-1,1] space, clamped back. A [main | wrist] frame is jittered as
        one image; a multi-camera canvas is jittered per camera tile (contrast about that camera's own
        mean), so empty / dropped slots stay exactly black."""
        p = self._cur_photo
        if p is None or not self.is_train or not self.photometric_aug_enabled:
            return video
        out = video * 2.0 - 1.0                                   # [0,1] -> [-1,1]
        if p["brightness"] is not None:
            out = out + float(p["brightness"])
        if p["contrast"] is not None:
            mean = out.mean(dim=(1, 2, 3), keepdim=True)
            out = (out - mean) * float(p["contrast"]) + mean
        if p["saturation"] is not None:
            r_, g_, b_ = out[:, 0:1], out[:, 1:2], out[:, 2:3]
            gray = (0.2989 * r_ + 0.5870 * g_ + 0.1140 * b_).repeat(1, 3, 1, 1)
            out = gray + float(p["saturation"]) * (out - gray)
        if p["noise"] is not None:
            out = out + torch.randn_like(out) * float(p["noise"])
        return ((out.clamp(-1.0, 1.0) + 1.0) / 2.0)               # [-1,1] -> [0,1]


    # ------------------------------------------------------------------ sampling
    def _contact_moments(self, leaf: str, total: int) -> list[int]:
        """Frames where a robot-object contact begins (onset) or ends (release),
        derived from ``contacts.json`` (``per_frame_contacts`` -> any record with
        ``robot_object == True``). Gripper keyframes are NOT used. Cached per leaf."""
        if leaf in self._contact_cache:
            return [m for m in self._contact_cache[leaf] if 0 <= m < total]
        moments: list[int] = []
        cpath = os.path.join(leaf, self.contact_filename)
        if os.path.isfile(cpath):
            try:
                per_frame = json.load(open(cpath)).get("per_frame_contacts", []) or []
                has = [bool(any(r.get("robot_object") for r in (fr or []))) for fr in per_frame]
                # onset (False->True) and release (True->False) transitions
                moments = [i for i in range(1, len(has)) if has[i] != has[i - 1]]
            except (OSError, json.JSONDecodeError, AttributeError, TypeError):
                moments = []
        self._contact_cache[leaf] = moments
        return [m for m in moments if 0 <= m < total]

    def _sample_window(self, leaf: str, total: int) -> list[int]:
        """Window indices: **sparse history** (every ``history_frame_stride`` real
        frames, ending at the anchor = the "current" frame) followed by a **dense
        prediction** (stride 1, from anchor+1). With ``contact_bias_prob`` the
        window is shifted so its real-frame span contains a contact onset/release
        moment. Returns ``clip_len`` strictly-increasing indices."""
        H, P, s = self.num_history_frames, self.num_pred_frames, self.history_frame_stride
        anchor_min = (H - 1) * s            # earliest anchor so the sparse history fits
        anchor_max = total - 1 - P          # latest anchor so the dense pred fits
        if anchor_max <= anchor_min:
            anchor = anchor_min             # episode just barely fits (caller enforces length)
        else:
            anchor = self.rng.randint(anchor_min, anchor_max)
            if self.contact_bias_prob > 0 and self.rng.random() < self.contact_bias_prob:
                moments = self._contact_moments(leaf, total)
                if moments:
                    m = self.rng.choice(moments)
                    # choose anchor so the moment lands inside [anchor-(H-1)*s, anchor+P]
                    lo = max(anchor_min, m - P)
                    hi = min(anchor_max, m + (H - 1) * s)
                    if lo <= hi:
                        anchor = self.rng.randint(lo, hi)
        history = [anchor - (H - 1 - i) * s for i in range(H)]  # sparse, ends at anchor
        pred = [anchor + 1 + j for j in range(P)]               # dense future
        return [max(0, min(int(x), total - 1)) for x in (history + pred)]

    # ------------------------------------------------------------------ caption
    @staticmethod
    def _caption_from_path(path: str) -> str:
        return _caption_from_path(path)

    def _caption_for_leaf(self, leaf: str) -> str:
        # FDM/IDM pretraining is instruction-free BY DESIGN (see ``force_neutral_caption``):
        # every episode gets the same task-neutral seed, even when the episode carries a real
        # ``lang``. Only a downstream subclass that clears ``_ALLOW_NEUTRAL_CAPTION`` reads it.
        if self.force_neutral_caption:
            return NEUTRAL_CAPTION_SEED
        caption = self._caption_cache.get(leaf)
        if caption is None:
            caption = load_gripperhead_caption(leaf)
            self._caption_cache[leaf] = caption
        return caption

    # ------------------------------------------------------------------ sharding
    def _current_episodes(self) -> list[dict[str, Any]]:
        """This rank's episode view. ``RankPartitionedDataLoader`` sets
        ``shard_rank`` / ``shard_world_size`` (forwarded from the
        ``ActionSFTDataset`` wrapper); each rank takes a disjoint stride of
        episodes so multi-GPU/-node training pulls ~1/world_size of the data
        instead of all of it. Recomputed only when the
        (rank, world_size) pair changes."""
        key = (int(self.shard_rank), int(self.shard_world_size))
        if self._shard_key != key:
            ws = max(1, key[1])
            r = key[0] % ws
            sub = self.episodes[r::ws] if ws > 1 else self.episodes
            # Never empty: if world_size > num_episodes some ranks would get [],
            # which would crash; fall back to the full pool for those ranks.
            self._sharded_episodes = sub if sub else self.episodes
            self._shard_key = key
            if ws > 1:
                log.info(
                    f"[GripperheadFDMDataset] shard rank {r}/{ws}: "
                    f"{len(self._sharded_episodes)}/{len(self.episodes)} episodes",
                    rank0_only=False,
                )
        return self._sharded_episodes

    def _maybe_reseed(self) -> None:
        """Reseed the window-sampling RNG once per (rank, worker) so different
        ranks / dataloader workers draw different windows + augmentations for the
        same episode. The dedicated ``random.Random(seed)`` is NOT touched by
        torch's per-worker seeding, so without this every worker would sample the
        identical window. Deterministic given (seed, shard_rank, worker_id)."""
        if self._seeded:
            return
        from torch.utils.data import get_worker_info
        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        self.rng = random.Random(self.seed + 1_000_003 * int(self.shard_rank) + 9_176 * int(wid))
        self._seeded = True

    # ------------------------------------------------------------------ dunder
    def __len__(self) -> int:
        # Equal across ranks (ceil(total / world_size)) so the per-rank DataLoaders
        # match length under DDP; the multiplier keeps the packer from hitting an
        # epoch boundary. __getitem__ wraps indices via ``% len(sharded_episodes)``.
        import math
        ws = max(1, int(getattr(self, "shard_world_size", 1)))
        per_rank = max(1, math.ceil(len(self.episodes) / ws))
        return per_rank * self.dataset_multiplier

    def __getitem__(self, index: int) -> dict[str, Any]:
        # Resilient: skip bad / TOO-SHORT episodes instead of crashing the run.
        # Spread with a prime stride first (escape a local cluster of bad episodes
        # fast), then fall back to a dense linear sweep so EVERY episode is tried;
        # only a dataset with no loadable episode at all raises.
        self._maybe_reseed()
        eps = self._current_episodes()
        n = len(eps)
        start = int(index) % n
        last_err: Optional[Exception] = None
        warned = 0
        tried = set()
        spread = min(n, 64)
        for a in range(spread + n):  # a<spread: prime-stride spread; else: linear sweep of the rest
            idx = (start + a * 7919) % n if a < spread else (start + (a - spread)) % n
            if idx in tried:
                continue
            tried.add(idx)
            try:
                return self._load_sample(idx)
            except Exception as e:  # noqa: BLE001 - want to skip ANY bad sample
                last_err = e
                if warned < 16:  # a bad region can be large; cap the log spam
                    log.warning(
                        f"[GripperheadFDMDataset] skipping bad sample (episode "
                        f"{eps[idx]['path']}): {e!r}"
                    )
                    warned += 1
            finally:
                self._mv_frames = None  # drop this sample's decoded side cameras (multi-camera tiling)
        raise RuntimeError(
            f"failed to load any valid sample after trying all {n} episodes "
            f"from index {index}: {last_err!r}"
        )

    def _choose_sample_mode(self) -> str:
        """Per-sample task mode. Fixed for forward_dynamics/inverse_dynamics; a per-sample coin-flip
        (prob ``joint_p_inverse`` of inverse) for "joint". Only "joint" draws from the RNG."""
        if self.task_mode == "joint":
            return "inverse_dynamics" if self.rng.random() < self.joint_p_inverse else "forward_dynamics"
        return self.task_mode

    # ------------------------------------------------------------------ raw episode load
    def _raw_load(self, leaf: str) -> tuple:
        """Decode + validate ONE episode's raw arrays from disk:
        ``(mats, gopen, rgb_frames, total)``. Raises (-> the sample is skipped) on a bad,
        length-mismatched or TOO-SHORT episode."""
        mats, gopen = self._load_pose(leaf)  # validated (raises -> skip)

        rgb_path = self._resolve_rgb(leaf, _RGB_CANDIDATES)
        if rgb_path is None:
            raise FileNotFoundError(f"no RGB video: {leaf}")
        rgb_frames = self._read_video(rgb_path)  # (Tv,H,W,C) uint8 — one decode

        # Robustness: require video and pose to agree in
        # length, and enough frames for one contiguous window; else skip.
        n_pose, n_rgb = len(mats), len(rgb_frames)
        if n_pose != n_rgb:
            raise ValueError(f"pose/RGB length mismatch ({n_pose} vs {n_rgb}): {leaf}")
        if n_rgb < self.min_frames:
            raise ValueError(
                f"episode too short ({n_rgb} < required span {self.min_frames} for "
                f"hist {self.num_history_frames}@stride{self.history_frame_stride} + pred {self.num_pred_frames}): {leaf}"
            )
        total = n_rgb
        return mats, gopen, rgb_frames, total

    def _load_sample(self, index: int) -> dict[str, Any]:
        eps = self._current_episodes()
        epi = eps[int(index) % len(eps)]
        leaf = epi["path"]
        mats, gopen, rgb_frames, total = self._raw_load(leaf)

        # Per-sample task mode (fixed, or a joint coin-flip). Drives the emitted "mode" and gates the
        # action-CFG null below (null only applies to forward samples, where the action is conditioning).
        mode = self._choose_sample_mode()

        # ONE photometric-jitter draw for this sample, BEFORE any item is built, so the single-item
        # path and every multi-item item (calib / history / current+future) share the same shift.
        self._sample_photometric()
        # ONE camera-slot assignment + view dropout for this sample (multi-camera tiling only), shared the same way.
        self._sample_multiview_plan(leaf)

        # Multi-item construction ([calib x K?] + [history?] + [current+future]) whenever calibration
        # is on or history is a separate item (num_history_frames > 1). Otherwise fall through to the
        # plain current+future joint clip (single VAE item) below.
        if self.use_calibration or self.num_history_frames > 1:
            return self._load_sample_multiitem(leaf, epi, mats, gopen, rgb_frames, total, mode)

        indices = self._sample_window(leaf, total)

        # RGB view (main + optional wrist, or the multi-camera tiling), with the photometric jitter.
        video = self._build_rgb_view(leaf, rgb_frames, indices)

        if self.action_source == "pose":
            action, initial_pose = self._build_action(mats[indices], gopen[indices])  # (clip_len-1, act_dim)
        else:
            # Same single axis-augmentation draw as _build_action; the commands are conjugated instead of the poses.
            item_actions = self._sample_actions(leaf, mats, gopen, total, self._sample_axis_st())
            action = item_actions.item(indices)                                   # (clip_len-1, 7)
            initial_pose = torch.from_numpy(item_actions.mats[indices[0]].copy()).float()

        idle_frames = compute_idle_frames(
            action, self._spec,
            eps_t=5e-3 / self.fps, eps_r=np.deg2rad(1.5) / self.fps, eps_g=1e-2,
            joint_threshold=5e-3 / self.fps, min_streak=3,
        )

        # Null action (classifier-free guidance): during training, with p_null_action, emit the null
        # sentinel (6D delta zeroed + gripper=-1). See _null_action: with 7D euler an all-zero action
        # is a valid stay-still action (ambiguous), so the gripper=-1 sentinel marks the unconditional
        # branch unambiguously.
        if self.is_train and self.p_null_action > 0 and mode == "forward_dynamics" and self.rng.random() < self.p_null_action:
            action = self._null_action(action)

        formatted_video = (video * 255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 0, 2, 3)  # (C,T,H,W) uint8
        return {
            "ai_caption": self._caption_for_leaf(leaf),
            "video": formatted_video,
            "action": action,
            "conditioning_fps": torch.tensor(self.fps, dtype=torch.long),
            "mode": mode,
            "domain_id": torch.tensor(self.domain_id, dtype=torch.long),
            "viewpoint": self.viewpoint,
            "idle_frames": torch.tensor(idle_frames, dtype=torch.long),
            "initial_pose": initial_pose,
            "path": leaf,
            "episode": epi.get("episode", "expert"),
        }

    def _build_view(self, leaf: str, main_frames: np.ndarray, wrist_cands: tuple[str, ...],
                    indices: list[int]) -> torch.Tensor:
        """One square view, or ``[main | wrist]`` side-by-side (2:1 wide) when ``use_wrist``.

        Each view is center-square-cropped BEFORE the concat (cropping the concatenated pair would
        slice through both). A missing wrist video falls back to a BLACK right half so the item shape
        stays consistent with the wide tier (episodes are not filtered on wrist presence)."""
        vid = self._center_square_crop(self._frames_to_tensor(main_frames, indices))  # (L,C,H,H) [0,1]
        if self.use_wrist:
            wp = self._resolve_rgb(leaf, wrist_cands)
            wrist = (self._center_square_crop(self._frames_to_tensor(self._read_video(wp), indices))
                     if wp is not None else torch.zeros_like(vid))
            vid = self._concat_views(vid, wrist)
        return vid

    @staticmethod
    def _concat_views(main: torch.Tensor, wrist: torch.Tensor) -> torch.Tensor:
        """``[main | wrist]`` SIDE-BY-SIDE -> (L,C,H,2W): main LEFT, wrist RIGHT.

        Pairs with the wide ``"<res>_w2"`` tier, so each view keeps a full undistorted square."""
        import torch.nn.functional as F
        _, _, h, w = main.shape
        if wrist.shape[-2:] != (h, w):
            wrist = F.interpolate(wrist, size=(h, w), mode="bilinear", align_corners=False)
        return torch.cat([main, wrist], dim=-1)

    def _build_rgb_view(self, leaf: str, main_frames: np.ndarray, indices: list[int]) -> torch.Tensor:
        """The item's RGB frames (L,C,H,W) in [0,1], with this sample's photometric jitter applied.

        Multi-camera tiling jitters each camera tile separately (contrast about that camera's own mean) so
        empty / dropped slots stay exactly black; otherwise this is ``_build_view`` + ``_maybe_photometric``."""
        if self.multiview_layout != "none":
            return self._compose_multiview(leaf, main_frames, indices)
        return self._maybe_photometric(self._build_view(leaf, main_frames, _WRIST_CANDIDATES, indices))

    # ------------------------------------------------------------------ multi-camera tiling
    def _init_multiview_geometry(
        self,
        *,
        layout: object,
        cell_size: int,
        cell_aspect: object,
        wrist_crop_y: float,
        random_crop_y: bool,
        crop_y_range_third_person: object,
        crop_y_range_wrist: object,
        shuffle: object,
        max_third_person: int,
        p_drop1: float,
        p_drop2: float,
    ) -> None:
        """Parse + store the multi-camera tiling knobs and the canvas geometry. ``layout="none"`` stores only
        ``multiview_layout`` (tiling off). Shared by ``__init__`` and :meth:`multiview_eval_tiler`, so a training
        sample and an evaluation canvas are laid out by ONE piece of code. ``cell_size`` is used as given (the
        ``0`` -> default resolution happens in the dataset factory / the eval tiler)."""
        self.multiview_layout = view_tiling.parse_layout(layout)
        if self.multiview_layout == "none":
            return
        self.multiview_cell_aspect = view_tiling.parse_cell_aspect(cell_aspect)
        self.multiview_wrist_crop_y = min(1.0, max(0.0, float(wrist_crop_y)))
        self.multiview_random_crop_y = bool(random_crop_y)
        self.multiview_crop_y_range_third_person = view_tiling.parse_crop_range(
            crop_y_range_third_person, "multiview_crop_y_range_third_person")
        self.multiview_crop_y_range_wrist = view_tiling.parse_crop_range(
            crop_y_range_wrist, "multiview_crop_y_range_wrist")
        self.multiview_shuffle = view_tiling.parse_shuffle(shuffle)
        self.multiview_max_third_person = max(1, int(max_third_person))
        self.multiview_p_drop1 = min(1.0, max(0.0, float(p_drop1)))
        self.multiview_p_drop2 = min(1.0 - self.multiview_p_drop1, max(0.0, float(p_drop2)))
        self._mv_cell_w = int(cell_size)
        self._mv_num_slots = view_tiling.num_slots(self.multiview_layout, self.multiview_max_third_person)
        self._mv_rects = view_tiling.slot_pixel_rects(
            self.multiview_layout, self._mv_cell_w, self.multiview_cell_aspect, self._mv_num_slots)
        self._mv_canvas_wh = view_tiling.canvas_size(
            self.multiview_layout, self._mv_cell_w, self.multiview_cell_aspect, self._mv_num_slots)
        self._mv_slot_areas = [w * h for _, _, w, h in self._mv_rects]

    @classmethod
    def multiview_eval_tiler(
        cls,
        *,
        layout: str = "strip",
        cell_size: int = 512,
        cell_aspect: str = "4x3",
        wrist_crop_y: float = 1.0,
        max_third_person: int = 2,
        base_resolution: int | str = 512,
        calib_dirname: str = "calibration",
    ) -> "GripperheadFDMDataset":
        """A COMPOSITION-ONLY instance that tiles cameras exactly like ``cls(is_train=False, multiview_layout=...)``.

        For evaluation scripts that read raw episode leaves themselves: no episode discovery, poses, actions or
        calibration segmentation -- only the camera tiling, through the training methods themselves:
        ``_view_roles``, ``_multiview_plan(leaf, None)`` / ``_sample_multiview_plan`` (canonical slots, no
        shuffle, no dropout, no RNG), ``_frames_to_item(main, indices, leaf=d)`` -> ``_compose_multiview``
        (fixed crop anchors: third-person 0.5, wrist ``wrist_crop_y``), ``_resolve_calib_dir`` and ``_read_video``.
        Composition is per frame, so tiling a whole clip once and slicing it equals tiling each item.
        ``multiview_eval.py`` wraps it with view dropping / tp0-camera pinning for evaluation scripts.

        ``cell_size=0`` resolves like the dataset factory (``view_tiling.default_cell_width``: ``base_resolution``
        for strip/grid, 256 for the heroes). The training-only knobs (shuffle, dropout, crop-anchor augmentation,
        photometric jitter) are off because they are off at ``is_train=False`` too.
        """
        layout = view_tiling.parse_layout(layout)
        if layout == "none":
            raise ValueError("multiview_eval_tiler needs a multi-camera layout, got 'none'")
        tiler = cls.__new__(cls)
        # Exactly the attributes the composition path reads; anything else is deliberately absent.
        tiler.is_train = False
        tiler.rng = None                  # the eval plan never draws; a stray draw fails loudly
        tiler.use_wrist = False
        tiler.photometric_aug_enabled = False
        tiler._cur_photo = None
        tiler._mv_frames = None
        tiler._cur_mv = None
        tiler.calib_dirname = str(calib_dirname)
        tiler.viewpoint = "concat_view"
        tiler._to_tensor = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True)])
        tiler._init_multiview_geometry(
            layout=layout,
            cell_size=int(cell_size) or view_tiling.default_cell_width(layout, base_resolution),
            cell_aspect=cell_aspect,
            wrist_crop_y=wrist_crop_y,
            random_crop_y=False,
            crop_y_range_third_person=(0.3, 0.65),
            crop_y_range_wrist=(0.5, 1.0),
            shuffle="fixed",
            max_third_person=max_third_person,
            p_drop1=0.0,
            p_drop2=0.0,
        )
        return tiler

    def _view_roles(self, d: str) -> dict[str, str]:
        """Camera videos under ``d`` by role: ``tp0`` = the main third-person camera (first
        ``_RGB_CANDIDATES`` hit), ``tp1..`` = its ``<main>_1..`` siblings, ``wrist``. Missing roles are absent."""
        roles: dict[str, str] = {}
        main = self._resolve_rgb(d, _RGB_CANDIDATES)
        if main is not None:
            roles[view_tiling.tp_role(0)] = main
            name = os.path.basename(os.path.dirname(main))
            for k in range(1, 16):
                p = os.path.join(d, f"{name}_{k}", "video.mp4")
                if not os.path.isfile(p):
                    break
                roles[view_tiling.tp_role(k)] = p
        wrist = self._resolve_rgb(d, _WRIST_CANDIDATES)
        if wrist is not None:
            roles[view_tiling.WRIST_ROLE] = wrist
        return roles

    def _sample_multiview_plan(self, leaf: str) -> None:
        """Draw this sample's slot assignment + view dropout (+ per-camera crop anchors) ONCE, from the episode
        leaf's cameras, before any item is built; calibration / history / current+future all reuse it. No-op (and
        no RNG consumed) when tiling is off; deterministic canonical order and fixed anchors at eval."""
        self._cur_mv = None
        self._mv_frames = None
        if self.multiview_layout == "none":
            return
        self._cur_mv = self._multiview_plan(leaf, self.rng if self.is_train else None)

    def _multiview_plan(self, leaf: str, rng: Optional[random.Random]) -> dict:
        roles = self._view_roles(leaf)
        if view_tiling.tp_role(0) not in roles:
            # The main camera was decoded, so its file vanished; planning without it would black it out.
            raise FileNotFoundError(f"no main camera video under {leaf}")
        slots, dropped = view_tiling.plan_slots(
            self._mv_num_slots,
            [r for r in roles if r != view_tiling.WRIST_ROLE],
            view_tiling.WRIST_ROLE in roles,
            slot_areas=self._mv_slot_areas,
            shuffle=self.multiview_shuffle,
            rng=rng,
            p_drop1=self.multiview_p_drop1,
            p_drop2=self.multiview_p_drop2,
            max_third_person=self.multiview_max_third_person,
        )
        plan = {"slots": slots, "dropped": dropped}
        if rng is not None and self.multiview_random_crop_y:
            # One independent anchor per camera, drawn in canonical role order after the slot/dropout draws.
            # Keyed by role, not slot, so it follows the camera wherever it is placed.
            plan["crop_y"] = {
                role: rng.uniform(*(self.multiview_crop_y_range_wrist if role == view_tiling.WRIST_ROLE
                                    else self.multiview_crop_y_range_third_person))
                for role in roles
            }
        return plan

    def _side_view_frames(self, path: str) -> np.ndarray:
        """Decode a non-main camera video once per sample (the cache is dropped after every ``__getitem__``)."""
        if self._mv_frames is None:
            self._mv_frames = {}
        store = self._mv_frames
        frames = store.get(path)
        if frames is None:
            frames = self._read_video(path)
            store[path] = frames
        return frames

    @staticmethod
    def _view_tile(frames: np.ndarray, indices: list[int], w: int, h: int, crop_y: float = 0.5) -> torch.Tensor:
        """Frames -> (L,3,h,w) float [0,1]: indices clamped like ``_frames_to_tensor``, cropped to the slot
        aspect, then resized (antialiased) when the size differs. A too-wide source (16:9) loses both sides
        equally; a too-tall one loses rows, split by ``crop_y`` (0 = keep the top, 0.5 = center, 1 = keep the
        bottom)."""
        import torch.nn.functional as F
        n = len(frames)
        sel = frames[[max(0, min(int(i), n - 1)) for i in indices]]         # (L,H,W,C) uint8
        if sel.ndim == 3:
            sel = np.repeat(sel[..., None], 3, axis=-1)
        sel = sel[..., :3]
        H, W = sel.shape[1:3]
        if W * h > H * w:                    # too wide -> crop the sides
            cw, ch = H * w // h, H
        else:                                # too tall -> crop top/bottom
            cw, ch = W, W * h // w
        top, left = int((H - ch) * crop_y), (W - cw) // 2           # crop_y 0.5 == (H - ch) // 2
        sel = np.ascontiguousarray(sel[:, top:top + ch, left:left + cw])
        tile = torch.from_numpy(sel).permute(0, 3, 1, 2).float().div_(255.0)
        if (ch, cw) != (h, w):
            tile = F.interpolate(tile, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        return tile

    def _compose_multiview(self, leaf: str, main_frames: np.ndarray, indices: list[int]) -> torch.Tensor:
        """Tile the cameras of ``leaf`` (the episode leaf or its calibration dir) into one canvas
        (L,3,H,W) in [0,1] per this sample's plan. ``main_frames`` is ``leaf``'s already-decoded main camera
        (role ``tp0``). Empty, dropped or missing cameras are black. A side camera whose length differs from
        the main one raises, so the sample is skipped (or, for calibration, replaced by the null placeholder),
        and so does a canvas with no camera left (a calibration dir holding none of the sample's surviving cameras)."""
        plan = self._cur_mv if self._cur_mv is not None else self._multiview_plan(leaf, None)
        roles = self._view_roles(leaf)
        W, H = self._mv_canvas_wh
        canvas = torch.zeros((len(indices), 3, H, W), dtype=torch.float32)
        painted = 0
        for (x0, y0, w, h), role in zip(self._mv_rects, plan["slots"]):
            if role is None or role in plan["dropped"]:
                continue
            if role == view_tiling.tp_role(0):
                frames = main_frames
            else:
                path = roles.get(role)
                if path is None:
                    continue
                frames = self._side_view_frames(path)
                if len(frames) != len(main_frames):
                    raise ValueError(
                        f"camera {role} has {len(frames)} frames but the main camera has {len(main_frames)}: {path}")
            crop_y = plan.get("crop_y", {}).get(role)
            if crop_y is None:                   # eval / augmentation off: the fixed anchors
                crop_y = self.multiview_wrist_crop_y if role == view_tiling.WRIST_ROLE else 0.5
            canvas[:, :, y0:y0 + h, x0:x0 + w] = self._maybe_photometric(
                self._view_tile(frames, indices, w, h, crop_y))
            painted += 1
        if painted == 0:
            raise _NoCameraShown(f"none of the shown cameras {plan['slots']} (dropped {sorted(plan['dropped'])}) "
                                 f"exist under {leaf}")
        return canvas

    # ------------------------------------------------------------------ calibration (multi-item)
    def _frames_to_item(
        self,
        main_frames: np.ndarray,
        indices: list[int],
        *,
        leaf: Optional[str] = None,
    ) -> torch.Tensor:
        """Build one multi-item vision clip (C,L,H,W) uint8, preserving the configured view layout, with this
        sample's shared photometric jitter. The float -> uint8 conversion truncates (``.to(torch.uint8)``)."""
        if leaf is None:
            vid = self._maybe_photometric(self._center_square_crop(self._frames_to_tensor(main_frames, indices)))
        else:
            # History/current-future items use the same view layout as the single-item path.
            vid = self._build_rgb_view(leaf, main_frames, indices)
        return (vid * 255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 0, 2, 3)  # (C,L,H,W)

    def _action_from_poses(self, mats_slice: np.ndarray, gopen_slice: np.ndarray) -> torch.Tensor:
        """Per-frame delta action for one item (``len`` poses -> ``len-1`` deltas)."""
        poses_rel = pose_abs_to_rel(
            mats_slice, rotation_format=self.action_rotation_format,
            pose_convention=self.action_pose_convention,
            translation_scale=self.action_translation_scale, rotation_scale=self.action_rotation_scale,
        )  # (L-1, 3+rot_dim)
        grip = gopen_slice[1:].reshape(-1, 1)
        return torch.from_numpy(np.concatenate([poses_rel, grip], axis=-1).astype(np.float32))  # (L-1, 3+rot_dim+1)

    @staticmethod
    def _pad_last(indices: list[int], target_len: int, fallback_idx: int) -> list[int]:
        """Resize a frame-index list to ``target_len`` by repeating the LAST index at the back.
        Empty -> all ``fallback_idx``; longer -> truncate."""
        if target_len <= 0:
            return []
        if len(indices) == 0:
            return [int(fallback_idx)] * target_len
        if len(indices) >= target_len:
            return list(indices[:target_len])
        return list(indices) + [indices[-1]] * (target_len - len(indices))

    def _null_action(self, action: torch.Tensor) -> torch.Tensor:
        """Null action for action-CFG. The 6D pose delta is zeroed but the gripper (last dim) is set
        to a -1 SENTINEL: with 7D euler an all-zero action is a VALID "stay-still" (identity) action
        that collides with real idle frames, so zeroing alone is an ambiguous null. gripper is
        binarized to {0,1}, so -1 is an unambiguous out-of-distribution null marker. Preserved across
        rot6d/euler (last dim = gripper)."""
        out = torch.zeros_like(action)
        if out.shape[-1] > 0:
            out[..., -1] = -1.0
        return out

    def _resolve_calib_dir(self, leaf: str) -> Optional[str]:
        """The calibration dir: ``<leaf>/calibration``, else the sibling ``<leaf>/../calibration``."""
        for c in (os.path.join(leaf, self.calib_dirname),
                  os.path.join(os.path.dirname(leaf.rstrip("/")), self.calib_dirname)):
            if (os.path.isdir(c) and self._resolve_rgb(c, _RGB_CANDIDATES) is not None
                    and os.path.isfile(os.path.join(c, "pose.pkl"))):
                return c
        return None

    def _build_calib_items(self, calib_dir: str, axis_st: Optional[tuple[np.ndarray, float]] = None,
                           ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Load + segment the calibration clip -> (K video items, K action items).

        Each calib segment is one conditioning vision item + one paired (fully-conditioning)
        action block. Segmentation via calib_segments.build_calib_segment_indices (monotone-axis
        runs; ``move_range['movement_order']`` fixes per-axis sweep sign). ``axis_st`` (the sample's
        shared axis-augmentation transform) is applied to the calib POSES for the action blocks so
        they match the episode's augmented actions; segmentation still runs on the ORIGINAL poses so
        the per-axis run detection + move_order signs stay valid, and the calib VIDEO is untouched."""
        if self.action_source == "command":
            return self._build_calib_items_command(calib_dir, axis_st)
        calib_rgb = self._read_video(self._resolve_rgb(calib_dir, _RGB_CANDIDATES))
        d = pickle.load(open(os.path.join(calib_dir, "pose.pkl"), "rb"))
        cmats = np.asarray(d["gripper_matrix"], dtype=np.float32)
        copen = (np.asarray(d.get("gripper_open", np.ones(len(cmats))), dtype=np.float32)
                 > self.gripper_open_threshold).astype(np.float32)
        move_order = None
        mrp = os.path.join(calib_dir, "move_range.pkl")
        if os.path.isfile(mrp):
            try:
                move_order = pickle.load(open(mrp, "rb")).get("movement_order")
            except Exception:
                move_order = None
        n = min(len(cmats), len(calib_rgb))
        sub = list(range(0, n, self.calib_frame_interval)) or [0]
        cmats_act = self._apply_axis_st(cmats, *axis_st) if axis_st is not None else cmats  # augmented poses for actions
        # Detect runs on the RAW poses (keeps monotone-run detection + move_order signs valid) but
        # SELECT the positive set on the AUGMENTED poses, which is the action the model receives:
        # axis aug relabels the body frame, so the positive set before aug is not the one after it.
        seg_lists = build_calib_segment_indices(cmats[sub], self.calib_seg_len, self.calib_efficient,
                                                move_order,
                                                positive_body_actions=self.calib_positive_body_actions,
                                                action_mats=cmats_act[sub])
        vids, acts = [], []
        for seg in seg_lists:
            real = [sub[i] for i in seg]  # map subsampled indices back to raw calib frame indices
            vids.append(self._frames_to_item(calib_rgb, real, leaf=calib_dir))
            acts.append(self._action_from_poses(cmats_act[real], copen[real]))
        return vids, acts

    def _build_calib_items_command(self, calib_dir: str, axis_st: Optional[tuple[np.ndarray, float]] = None,
                                   ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """``action_source=command`` calibration: the same K (video, action) items, in the episode's command convention.

        With ``<calib>/physical_state.npz`` (every sim clip): the slots come from the clip's COMMAND strokes
        (``command_actions.calib_command_segments``: exactly 12 single-dimension strokes, else this raises and the
        caller uses the null calibration) and each slot's action is its commands summed / composed (calibration kind,
        off 1). Without it (RLBench): the world-pose segmentation of the pose path, with pose-derived pseudo-command
        actions (expert kind, off 0). Either way the sample's ``axis_st`` conjugates the commands (the slot order
        stays keyed to the raw stroke), and the video items are built as in the pose path."""
        calib_rgb = self._read_video(self._resolve_rgb(calib_dir, _RGB_CANDIDATES))
        with open(os.path.join(calib_dir, "pose.pkl"), "rb") as f:
            d = pickle.load(f)
        cmats = np.asarray(d["gripper_matrix"], dtype=np.float32)
        copen = (np.asarray(d.get("gripper_open", np.ones(len(cmats))), dtype=np.float32)
                 > self.gripper_open_threshold).astype(np.float32)
        initial_open = float(copen[0]) if len(copen) else 1.0
        ps = os.path.join(calib_dir, "physical_state.npz")
        if os.path.isfile(ps):
            action, split = read_physical_state_commands(ps)
            # Rows == video frames (strict): a slot's frames index both.
            steps = command_rows_to_steps(action, split, len(calib_rgb), initial_open, ps)
            segments = command_actions.calib_command_segments(action, self.calib_seg_len, efficient=self.calib_efficient)
            kind, source = "calibration", "calib_command"
        else:
            move_order = None
            mrp = os.path.join(calib_dir, "move_range.pkl")
            if os.path.isfile(mrp):
                try:
                    with open(mrp, "rb") as f:
                        move_order = pickle.load(f).get("movement_order")
                except Exception:  # noqa: BLE001 - same tolerance as the pose path
                    move_order = None
            n = min(len(cmats), len(calib_rgb))
            sub = list(range(0, n, self.calib_frame_interval)) or [0]
            seg_lists = build_calib_segment_indices(cmats[sub], self.calib_seg_len, self.calib_efficient, move_order,
                                                    positive_body_actions=self.calib_positive_body_actions)
            segments = [[sub[i] for i in seg] for seg in seg_lists]
            steps = command_actions.pose_fallback_steps(cmats, copen, open_threshold=self.gripper_open_threshold)
            kind, source = "expert", "calib_fallback"
        if axis_st is not None:
            steps = command_actions.conjugate_steps(steps, *axis_st)
        vids, acts = [], []
        for frames in segments:
            vids.append(self._frames_to_item(calib_rgb, frames, leaf=calib_dir))
            acts.append(torch.from_numpy(command_actions.action7_for_frames(
                steps, frames, kind, initial_open=initial_open)))
        self._count_action_source(source)
        return vids, acts

    # ------------------------------------------------------------------ multi-item window sampler
    def _counterfactual_breakpoint(self, leaf: str) -> Optional[int]:
        """Frame index where a SCRIPTED-DIVERGENCE counterfactual leaves the expert trajectory, or None.

        The leaf's metadata.json must say ``episode_type == "counterfactual"`` AND
        ``counterfactual_mode == "scripted_diverge"``; the index is ``breakpoint_step - record_start_step``
        (saved-frame indices). Other counterfactuals and expert episodes have no breakpoint and return None."""
        if leaf in self._cf_bp_cache:
            return self._cf_bp_cache[leaf]
        bp: Optional[int] = None
        try:
            path = os.path.join(leaf, "metadata.json")
            if os.path.isfile(path):
                with open(path) as f:
                    md = json.load(f)
                if (isinstance(md, dict)
                        and md.get("episode_type") == "counterfactual"
                        and md.get("counterfactual_mode") == "scripted_diverge"
                        and "breakpoint_step" in md):
                    bp = int(md["breakpoint_step"]) - int(md.get("record_start_step", 0))
        except Exception:  # noqa: BLE001 - a malformed metadata.json must never kill a sample
            bp = None
        self._cf_bp_cache[leaf] = bp
        return bp

    def _sample_anchor(self, leaf: str, total: int, mode: str) -> int:
        """Pick the current-frame anchor for the multi-item window. Placed so at least
        history_min_frames sparse history frames fit BEFORE it. Evaluation samples require the
        complete future horizon; training may use future_min_frames."""
        S, P = self.history_frame_stride, self.num_pred_frames
        # Scripted-divergence counterfactual: do NOT sample a random window -- pin the anchor to the
        # breakpoint, so history = the EXPERT trajectory before the divergence and the generated future
        # = the divergence itself. Anything else would mostly show windows that are pure expert (before
        # bp) or pure divergence (after bp), which is not what the counterfactual episode is there to
        # teach. Only the lower bound is relaxed: history indices clamp at 0 and pad, so a breakpoint
        # closer to the start is still usable.
        if self.cf_breakpoint_anchor:
            bp = self._counterfactual_breakpoint(leaf)
            if bp is not None:
                return max(0, min(int(bp), total - 2 if total >= 2 else 0))
        required_future = P if not self.is_train else self.future_min_frames
        if self.is_train:
            anchor_min = self.history_min_frames * S
            anchor_max = total - 1 - required_future
        else:
            anchor_min = self.num_history_frames * S
            anchor_max = total - 1 - required_future
        if anchor_max <= anchor_min:
            return max(0, min(anchor_min, total - 1))
        anchor = self.rng.randint(anchor_min, anchor_max)
        if self.contact_bias_prob > 0 and self.rng.random() < self.contact_bias_prob:
            moments = self._contact_moments(leaf, total)
            if moments:
                m = self.rng.choice(moments)
                lo = max(anchor_min, m - P)   # keep the contact within the (dense) future span
                hi = min(anchor_max, m)
                if lo <= hi:
                    anchor = self.rng.randint(lo, hi)
        return anchor

    def _sample_future_length(self, *, mode: str, available: int) -> int:
        """Return the number of real future frames; evaluation always gets the full horizon."""
        requested = (
            self.num_pred_frames
            if not self.is_train
            else self.rng.randint(self.future_min_frames, self.num_pred_frames)
        )
        return max(1, min(requested, available))

    def _pick_history_mask(self, *, k_hist: int, mode: str) -> Optional[dict]:
        """History-video/action masking. With prob ``p_mask_history``, draw a RECENT
        contiguous run of the TARGET modality's REAL history tokens to move out of conditioning (they
        get noised + predicted by the packer). Returns a per-sample override dict, or ``None`` when the
        feature is off / not applicable (no RNG consumed).

        Target modality by mode: ``forward_dynamics`` masks history VIDEO latents (the model must infer
        history video from the action stream, not copy it); ``inverse_dynamics`` masks history ACTION
        steps (the model must read the video to infer action, not extrapolate the history action).

        The override is ``{"item_index", "vision_frames", "action_steps"}`` where ``item_index`` is the
        LOCAL index of the history item within the per-sample item list (= number of prepended calib
        items). Uses the known real-history count ``k_hist``.
        """
        if not (self.is_train and self.p_mask_history > 0.0 and self.num_history_frames > 1):
            return None
        if int(k_hist) <= 0:
            return None
        if mode not in ("forward_dynamics", "inverse_dynamics"):
            return None
        if self.rng.random() >= self.p_mask_history:
            return None
        hist_item_index = self.calib_num_segments if self.use_calibration else 0
        if mode == "inverse_dynamics":
            # Target = ACTION. History action item has (H-1) steps; the REAL (non-padding) deltas are the
            # transitions between the k_hist real frames => (k_hist - 1). Mask a recent contiguous run.
            n_real = max(0, int(k_hist) - 1)
            if n_real < 1:
                return None
            seg_len = self.rng.randint(1, n_real)
            seg_end = n_real - 1  # most-recent real action step
            seg_start = seg_end - seg_len + 1
            return {"item_index": int(hist_item_index), "vision_frames": [],
                    "action_steps": list(range(seg_start, seg_end + 1))}
        # forward_dynamics: Target = VIDEO. History video item VAE-encodes H frames -> (H-1)//4+1 latents;
        # fully-real latents (all constituent frames real) = 1 + (k_hist - 1)//4. Mask a recent contiguous run.
        n_lat = (self.num_history_frames - 1) // 4 + 1
        n_real = min(n_lat, 1 + (int(k_hist) - 1) // 4)
        if n_real < 1:
            return None
        seg_len = self.rng.randint(1, n_real)
        seg_end = n_real - 1  # most-recent real history latent
        seg_start = seg_end - seg_len + 1
        return {"item_index": int(hist_item_index),
                "vision_frames": list(range(seg_start, seg_end + 1)), "action_steps": []}

    def _load_sample_multiitem(self, leaf, epi, mats, gopen, rgb_frames, total, mode) -> dict[str, Any]:
        """Multi-item sample ``[calib x K?] + [history?] + [current+future]`` — each entry is a
        SEPARATE VAE-encoded item with its own fully-conditioning action block, EXCEPT the final
        current+future item, whose future latents are the only ones generated. History (H sparse
        frames strictly BEFORE the current frame) is included when num_history_frames > 1;
        calibration segments are prepended when use_calibration. One window sampler +
        _frames_to_item / one per-sample action source (_sample_actions) build every item."""
        anchor = self._sample_anchor(leaf, total, mode)
        H, P, S = self.num_history_frames, self.num_pred_frames, self.history_frame_stride

        def clamp(x: int) -> int:
            return max(0, min(int(x), total - 1))

        # Axis augmentation: sample ONE transform per sample and apply it to the episode actions (via the per-sample
        # action source) AND to the calibration actions below (in _build_calib_items), so calibration / history /
        # current+future all share the same relabel (a no-op when axis aug is off / eval). pose: R @ S on the poses;
        # command: the command vectors are conjugated (mats stays raw).
        axis_st = self._sample_axis_st()
        item_actions = self._sample_actions(leaf, mats, gopen, total, axis_st)
        mats = item_actions.mats

        # Calibration inclusion decided FIRST — it drives the history coupling below (a null/dropped
        # calibration FORCES history, so the sample still carries embodiment motion cues).
        calib_present = False
        calib_v = calib_a = None
        if self.use_calibration:
            calib_dir = self._resolve_calib_dir(leaf)
            include_calib = calib_dir is not None and ((not self.is_train) or (self.rng.random() < self.p_include_calibration))
            if include_calib:
                try:
                    calib_v, calib_a = self._build_calib_items(calib_dir, axis_st)
                    calib_present = True
                except Exception as e:  # noqa: BLE001 - fall back to null placeholder on any calib read error
                    if not isinstance(e, _NoCameraShown):  # expected under view dropout; not worth a warning
                        log.warning(f"[GripperheadFDMDataset] calib load failed ({calib_dir}): {e!r}; using null placeholder")
                    calib_v = calib_a = None

        available_future = total - 1 - anchor
        try:
            k_fut = self._sample_future_length(mode=mode, available=available_future)
        except ValueError as error:
            raise ValueError(f"{error}: {leaf}") from error
        fut_real = [anchor + 1 + j for j in range(k_fut)]
        cf_idx = [clamp(anchor)] + [clamp(x) for x in self._pad_last(fut_real, P, anchor + k_fut)]
        cf_vid = self._frames_to_item(
            rgb_frames, cf_idx, leaf=leaf
        )  # (C,P+1,h,w) -> P//4+1 latents
        cf_act = item_actions.item(cf_idx)  # (P, D) — future-driving action
        if self.is_train and self.p_null_action > 0 and mode == "forward_dynamics" and self.rng.random() < self.p_null_action:
            cf_act = self._null_action(cf_act)  # action-CFG null (sentinel) on the future-driving action only
        C_, _, h_, w_ = cf_vid.shape

        video_items: list[torch.Tensor] = []
        action_items: list[torch.Tensor] = []
        history_mask: Optional[dict] = None  # history-masking override (None => no masking)

        # calibration items: real segments, or black null placeholders (calibration-CFG).
        if self.use_calibration:
            if calib_v is None:
                calib_v = [torch.zeros((C_, self.calib_seg_len, h_, w_), dtype=torch.uint8)
                           for _ in range(self.calib_num_segments)]
                calib_a = [torch.zeros((max(1, self.calib_seg_len) - 1, cf_act.shape[1]), dtype=torch.float32)
                           for _ in range(self.calib_num_segments)]
            video_items += calib_v
            action_items += calib_a

        # history item (only when num_history_frames > 1). Coupling:
        #   - calibration REAL this sample  -> history OPTIONAL (prob p_include_history), min 0 frames;
        #   - calibration NULL/dropped/off  -> history FORCED, >= history_min_frames real frames.
        # Draw k_hist MOST-RECENT sparse frames (stride S, before current), last-frame-pad the tail to H
        # (all = current frame when k_hist == 0). The ENCODED item length stays H.
        if self.num_history_frames > 1:
            if calib_present:
                include_hist = (not self.is_train) or (self.rng.random() < self.p_include_history)
                hist_min = 0
            else:
                include_hist = True
                hist_min = self.history_min_frames
            if not include_hist:
                k_hist = 0
            elif not self.is_train:
                k_hist = min(H, anchor // S)
            else:
                k_hist = sample_history_real_frames(
                    self.rng,
                    minimum=hist_min,
                    maximum=H,
                    available=anchor // S,
                )
            hist_idx = build_padded_sparse_history_indices(
                anchor=anchor,
                num_history_frames=H,
                history_frame_stride=S,
                num_real_frames=k_hist,
            )
            hist_vid = self._frames_to_item(rgb_frames, hist_idx, leaf=leaf)
            hist_act = item_actions.item(hist_idx)
            video_items.append(hist_vid)
            action_items.append(hist_act)
            # History masking: pick a recent contiguous run of the target modality's REAL history tokens to
            # move out of conditioning (predicted). None unless ``p_mask_history`` > 0 fires.
            history_mask = self._pick_history_mask(k_hist=k_hist, mode=mode)

        video_items.append(cf_vid)
        action_items.append(cf_act)

        idle_frames = compute_idle_frames(
            cf_act, self._spec,
            eps_t=5e-3 / self.fps, eps_r=np.deg2rad(1.5) / self.fps, eps_g=1e-2,
            joint_threshold=5e-3 / self.fps, min_streak=3,
        )
        return {
            "ai_caption": self._caption_for_leaf(leaf),
            "video": video_items,
            "action": action_items,
            "conditioning_fps": torch.tensor(self.fps, dtype=torch.long),
            "mode": mode,
            # History-masking override (None => no history masking). Consumed + popped in
            # ActionTransformPipeline._call_multiitem so it never reaches collation.
            "history_mask": history_mask,
            # Number of leading CALIBRATION items in this sample's item list (0 when calib is off). Used
            # by the model's paired distillation to null the student's calibration; harmless
            # otherwise. Always the first `num_calib_items` items are calibration.
            "num_calib_items": torch.tensor(
                self.calib_num_segments if self.use_calibration else 0, dtype=torch.long
            ),
            "domain_id": torch.tensor(self.domain_id, dtype=torch.long),
            "viewpoint": self.viewpoint,
            "idle_frames": torch.tensor(idle_frames, dtype=torch.long),
            "initial_pose": torch.from_numpy(mats[anchor].copy()).float(),
            "path": leaf,
            "episode": epi.get("episode", "expert"),
        }


def get_gripperhead_fdm_sft_dataset(
    *,
    roots: list[str] | str = "",
    resolution: str | int = 512,
    num_history_frames: int = 25,
    num_pred_frames: int = 16,
    history_frame_stride: int = 3,
    fps: float = 15.0,
    domain: str = "gripperhead",
    use_wrist: bool = False,
    is_train: bool = True,
    # Task mode: "forward_dynamics" | "inverse_dynamics" | "joint" (per-sample coin-flip).
    # See GripperheadFDMDataset. joint_p_inverse = P(a sample is inverse) when task_mode="joint".
    task_mode: str = "forward_dynamics",
    joint_p_inverse: float = 0.5,
    # --- action delta convention (backward_framewise | backward_anchored) ---
    action_pose_convention: str = "backward_framewise",
    # --- action representation scale: euler_xyz + cm + degrees => 7D (the shipped recipe) ---
    action_rotation_format: str = "euler_xyz",
    action_translation_scale: float = 100.0,
    action_rotation_scale: float = 57.2958,
    # --- calibration segments ---
    use_calibration: bool = True,
    calib_num_segments: int = 12,
    calib_seg_len: int = 5,
    calib_frame_interval: int = 3,
    calib_positive_body_actions: bool = False,
    p_include_history: float = 0.75,
    p_include_calibration: float = 0.9,
    history_min_frames: int = 9,
    future_min_frames: int = 5,
    p_null_action: float = 0.1,
    contact_bias_prob: float = 0.5,
    axis_aug_enabled: bool = True,
    axis_aug_mode: str = "all",
    p_pose_axis_aug: float = 0.9,
    photometric_aug_enabled: bool = True,
    include_counterfactual: bool = True,
    # Scripted-divergence counterfactuals (metadata.json breakpoint): pin the window anchor to the breakpoint.
    cf_breakpoint_anchor: bool = True,
    include_perturb: bool = True,
    dataset_multiplier: int = 1000,
    episodes_cache_path: Optional[str] = None,
    max_action_dim: int = 64,
    cfg_dropout_rate: float = 0.1,
    tokenizer_config: dict | None = None,
    append_viewpoint_info: bool = True,
    append_duration_fps_timestamps: bool = True,
    append_resolution_info: bool = True,
    seed: int = 0,
    # History-video/action masking. With prob p_mask_history a recent contiguous run of the TARGET
    # modality's REAL history tokens is moved out of conditioning (predicted): forward => history
    # VIDEO latents, inverse => history ACTION steps. Only active on the multi-item path
    # (num_history_frames > 1) during training; 0.0 = OFF.
    p_mask_history: float = 0.0,
    # --- multi-camera tiling (see GripperheadFDMDataset / view_tiling.py) ---
    # multiview_cell_size 0 = ``resolution`` for strip/grid, 256 for the hero layouts.
    multiview_layout: str = "strip",
    multiview_cell_size: int = 512,
    multiview_cell_aspect: str = "4x3",
    multiview_wrist_crop_y: float = 1.0,
    multiview_random_crop_y: bool = True,
    multiview_crop_y_range_third_person: Any = (0.3, 0.65),
    multiview_crop_y_range_wrist: Any = (0.5, 1.0),
    multiview_shuffle: str = "third_person",
    multiview_max_third_person: int = 2,
    multiview_p_drop1: float = 0.1,
    multiview_p_drop2: float = 0.05,
    # --- action source: "command" (native commands / pose-derived pseudo-commands) | "pose" ---
    action_source: str = "command",
) -> ActionSFTDataset:
    """Build the gripperhead forward/inverse-dynamics SFT dataset (RoboCasa / LIBERO / RLBench).

    Defaults mirror the shipped pretraining recipe, whose single source of truth is
    ``GripperheadConfig`` in ``cosmos_framework/configs/toml_config/sft_config.py`` (the
    ``[gripperhead]`` TOML block). ``gripperhead_recipe_defaults_test.py`` pins the two together.

    ``num_history_frames`` past frames condition the generation of ``num_pred_frames`` future
    frames. The history is sampled SPARSELY (every ``history_frame_stride`` real frames) and the
    prediction DENSELY (stride 1), so the conditioning covers a longer past at a lower temporal rate.

    Notable knobs:
    - ``contact_bias_prob``: probability the window is shifted to contain a robot-object contact
      onset/release moment (from ``contacts.json``).
    - ``p_null_action``: probability (training only) the action is zeroed -> the model's action-CFG
      unconditional branch.
    - ``multiview_layout``: tile the third-person cameras + wrist into one frame and switch to the
      matching ``"mv_*"`` tier (the shipped recipe: strip of three 512x384 cells -> 1536x384;
      excludes ``use_wrist``).
    - ``use_wrist``: stitch ``[main | wrist]`` side-by-side (2:1) and switch to the wide
      ``"<res>_w2"`` tier (single-view layout only).
    - ``action_source="command"``: native controller commands (base frame, cm / euler deg) instead
      of realized pose deltas; leaves without ``physical_state.npz`` use pose-derived
      pseudo-commands (see ``command_actions.py``).
    - ``is_train=False`` disables null-action, axis aug and photometric aug (use for evaluation).
    """
    def _as_bool(x: Any) -> bool:
        return x if isinstance(x, bool) else str(x).strip().lower() in ("1", "true", "yes", "y", "on")
    use_wrist = _as_bool(use_wrist)
    is_train = _as_bool(is_train)
    use_calibration = _as_bool(use_calibration)
    calib_num_segments = int(calib_num_segments)

    # A side-by-side [main | wrist] frame is 2:1 wide -> use the dedicated wide tier so the transform
    # resizes to <res>h x 2*<res>w (e.g. 256 -> 256x512) instead of square.
    if use_wrist:
        wide = f"{resolution}_w2"
        from cosmos_framework.data.vfm.utils import VIDEO_RES_SIZE_INFO
        if wide not in VIDEO_RES_SIZE_INFO:
            raise ValueError(
                f"use_wrist=True needs a wide resolution tier '{wide}' in VIDEO_RES_SIZE_INFO; "
                f"available: {[k for k in VIDEO_RES_SIZE_INFO if k.endswith('_w2')]}"
            )
        resolution = wide

    multiview_layout = view_tiling.parse_layout(multiview_layout)
    if multiview_layout != "none":
        if use_wrist:
            raise ValueError("multiview_layout already tiles the wrist camera; set use_wrist=False")
        from cosmos_framework.data.vfm.utils import VIDEO_RES_SIZE_INFO
        from cosmos_framework.utils.vfm.data_utils import get_vision_data_resolution
        multiview_cell_size = int(multiview_cell_size) or view_tiling.default_cell_width(multiview_layout, resolution)
        multiview_max_third_person = max(1, int(multiview_max_third_person))
        aspect = view_tiling.parse_cell_aspect(multiview_cell_aspect)
        n_slots = view_tiling.num_slots(multiview_layout, multiview_max_third_person)
        tier = view_tiling.tier_key(multiview_layout, multiview_cell_size, aspect, n_slots)
        if tier not in VIDEO_RES_SIZE_INFO:
            raise ValueError(
                f"multiview tier '{tier}' (layout={multiview_layout}, cell={multiview_cell_size}, "
                f"aspect={aspect[0]}:{aspect[1]}) is not a supported size; available: "
                f"{sorted(k for k in VIDEO_RES_SIZE_INFO if k.startswith('mv_'))}"
            )
        W, H = view_tiling.canvas_size(multiview_layout, multiview_cell_size, aspect, n_slots)
        log.info(f"[gripperhead_fdm] multiview tier {tier}: canvas {W}x{H} (WxH), "
                 f"{(W // 32) * (H // 32)} tokens/latent-frame, shift bucket "
                 f"'{get_vision_data_resolution((H, W))}'")
        resolution = tier

    if not roots:
        raise ValueError("get_gripperhead_fdm_sft_dataset: `roots` is required (comma-separated is OK).")
    dataset = GripperheadFDMDataset(
        roots=roots,
        episodes_cache_path=episodes_cache_path,
        num_history_frames=num_history_frames,
        num_pred_frames=num_pred_frames,
        history_frame_stride=history_frame_stride,
        fps=fps,
        domain=domain,
        use_wrist=use_wrist,
        is_train=is_train,
        task_mode=str(task_mode).strip().lower(),
        joint_p_inverse=float(joint_p_inverse),
        action_pose_convention=str(action_pose_convention).strip(),
        action_rotation_format=str(action_rotation_format).strip(),
        action_translation_scale=float(action_translation_scale),
        action_rotation_scale=float(action_rotation_scale),
        use_calibration=use_calibration,
        calib_num_segments=calib_num_segments,
        calib_seg_len=calib_seg_len,
        calib_frame_interval=calib_frame_interval,
        calib_positive_body_actions=_as_bool(calib_positive_body_actions),
        p_include_history=p_include_history,
        p_include_calibration=p_include_calibration,
        history_min_frames=history_min_frames,
        future_min_frames=future_min_frames,
        p_null_action=p_null_action,
        contact_bias_prob=contact_bias_prob,
        axis_aug_enabled=axis_aug_enabled,
        axis_aug_mode=axis_aug_mode,
        p_pose_axis_aug=p_pose_axis_aug,
        photometric_aug_enabled=_as_bool(photometric_aug_enabled),
        include_counterfactual=_as_bool(include_counterfactual),
        cf_breakpoint_anchor=_as_bool(cf_breakpoint_anchor),
        include_perturb=_as_bool(include_perturb),
        dataset_multiplier=dataset_multiplier,
        seed=seed,
        p_mask_history=float(p_mask_history),
        multiview_layout=multiview_layout,
        multiview_cell_size=int(multiview_cell_size),
        multiview_cell_aspect=str(multiview_cell_aspect),
        multiview_wrist_crop_y=float(multiview_wrist_crop_y),
        multiview_random_crop_y=_as_bool(multiview_random_crop_y),
        multiview_crop_y_range_third_person=multiview_crop_y_range_third_person,   # parsed by the dataset
        multiview_crop_y_range_wrist=multiview_crop_y_range_wrist,
        multiview_shuffle=str(multiview_shuffle),
        multiview_max_third_person=int(multiview_max_third_person),
        multiview_p_drop1=float(multiview_p_drop1),
        multiview_p_drop2=float(multiview_p_drop2),
        action_source=str(action_source),
    )
    transform = ActionTransformPipeline(
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        max_action_dim=max_action_dim,
        num_history_frames=num_history_frames,
        append_viewpoint_info=append_viewpoint_info,
        append_duration_fps_timestamps=append_duration_fps_timestamps,
        append_resolution_info=append_resolution_info,
    )
    return ActionSFTDataset(dataset, transform, resolution)
