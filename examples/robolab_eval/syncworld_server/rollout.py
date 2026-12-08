# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Conditioning of one generation window, on the official evaluation code of this repository.

``gen_window`` is the official ``examples/eval_gripperhead_fdm_rollout.py`` ``_gen_window`` structure (calibration
items + history item + current/future item -> ``build_fdm_batch_multiitem`` -> ``generate_samples_from_batch`` ->
``decode``) with the evaluation settings of the command-trained multi-view checkpoint:

- history: 25 frames at stride 3, padded like training (the official eval's ``history_indices``: the most recent real
  sparse frames, then the last real one repeated);
- action blocks: the command rows of the same frames (``robolab_commands.Commands.item``);
- sampling: action CFG 5.0 with the null branch on the future action only (``action_null_scope="last"``), UniPC,
  shift 5.0, a fixed seed.

Torch is imported lazily.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# The training caption of the current+future item (17 frames of 384x1536 at 15 fps); the server checks it against the
# official eval's ``eval_caption`` when it loads the model.
CAPTION = (
    "A robot arm interacts with the scene. This video contains concatenated views from multiple camera perspectives. "
    "The video is 1.0 seconds long and is of 15 FPS. This video is of 384x1536 resolution."
)


@dataclass(frozen=True)
class ConditioningConfig:
    """The frozen evaluation settings of the command-trained multi-view checkpoint."""

    num_history_frames: int = 25
    history_frame_stride: int = 3
    history_pad_mode: str = "train"
    num_pred_frames: int = 16
    calib_segments: int = 12
    calib_seg_len: int = 5
    calib_frame_interval: int = 3
    calib_positive_actions: bool = False
    action_convention: str = "backward_framewise"
    action_rot_format: str = "euler_xyz"
    action_trans_scale: float = 100.0
    action_rot_scale: float = 57.2958
    action_norm: str = "none"
    action_cfg_scale: float = 5.0
    action_null_scope: str = "last"
    num_steps: int = 20
    shift: float = 5.0
    seed: int = 0
    fps: float = 15.0
    use_calibration: bool = True

    @property
    def history_span(self) -> int:
        """Frames before the current one the history reads (25 x 3 = 75)."""
        return self.num_history_frames * self.history_frame_stride

    @property
    def encode_exact_durations(self) -> list[int]:
        """VAE item lengths that must encode without padding: calibration 5, history 25, current+future 17."""
        return sorted({self.num_pred_frames + 1, self.num_history_frames, self.calib_seg_len})

    def generate_kwargs(self) -> dict:
        """Keyword arguments of every ``generate_samples_from_batch`` call (besides the batch)."""
        return {"guidance": 1.0, "action_guidance": self.action_cfg_scale, "seed": [self.seed],
                "num_steps": self.num_steps, "shift": self.shift, "action_null_scope": self.action_null_scope}


def gen_window(ev, model, ep_frames, gen_frames, cmds, caption_text: str, calib_v, calib_a, start: int,
               config: ConditioningConfig, device):
    """Generate ONE window whose current frame is ``start``: current = ``gen_frames[start]`` (real in round 0, generated
    after write-back), history from ``gen_frames``, future placeholders from ``ep_frames``. ``ev`` is the official eval
    module (``build_fdm_batch_multiitem``, ``_to_u8``, ``history_indices``). Returns the decoded current+future window
    (P+1, H, W, C) uint8, the conditioning current frame included."""
    import torch

    T = ep_frames.shape[0]
    P = config.num_pred_frames

    def clamp(x: int) -> int:
        return max(0, min(int(x), T - 1))

    cf_idx = [clamp(start)] + [clamp(start + 1 + j) for j in range(P)]  # current + P future (clamped)
    cf_frames = torch.stack([gen_frames[clamp(start)]] + [ep_frames[clamp(start + 1 + j)] for j in range(P)], dim=1)
    cf_act = torch.from_numpy(np.ascontiguousarray(cmds.item(cf_idx)))
    items_v = list(calib_v) if config.use_calibration else []
    items_a = list(calib_a) if config.use_calibration else []
    hist_idx = ev.history_indices(start, T, config.num_history_frames, config.history_frame_stride)
    hist_frames = torch.stack([gen_frames[i] for i in hist_idx], dim=1)
    hist_act = torch.from_numpy(np.ascontiguousarray(cmds.item(hist_idx)))
    items_v.append(ev._to_u8(hist_frames))
    items_a.append(hist_act)
    items_v.append(ev._to_u8(cf_frames))  # current+future item LAST (the generated one)
    items_a.append(cf_act)
    batch = ev.build_fdm_batch_multiitem(model, items_v, items_a, caption_text, device, fps=config.fps)
    with torch.no_grad():
        outputs = model.generate_samples_from_batch(batch, **config.generate_kwargs())
        dec = model.decode(outputs["vision"][0])[0].clamp(-1, 1)  # (C,P+1,h,w)
    return ((dec.float().permute(1, 2, 3, 0) + 1) / 2 * 255).round().clamp(0, 255).byte().cpu().numpy()
