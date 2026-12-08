# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Wiring of the motion-weighted video loss (``video_motion_weight``) into ``OmniMoTModel``.

Runs the real hooks (``_video_motion_prepare`` / ``_video_motion_token_weights`` / ``_compute_losses``), and the real
``training_step`` with its data/pack/forward collaborators stubbed, on bare instances with a fake VAE ``encode`` that
counts its calls. No network, tokenizer or GPU is involved. The batch mirrors a multiview strip sample: 12
calibration items, a history item and the generated item (17 frames: anchor clean, 4 loss-bearing latents) on
a small strip3 canvas at 4:3 ([tp0 | tp1 | wrist], three 64x48 cells -> a 3x12 latent grid).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import cosmos_framework.model.vfm.omni_mot_model as omni_mot_model
from cosmos_framework.configs.base.defaults.model_config import RectifiedFlowTrainingConfig
from cosmos_framework.data.vfm.sequence_packing import ModalityData, PackedSequence
from cosmos_framework.model.vfm.diffusion.rectified_flow import RectifiedFlow
from cosmos_framework.model.vfm.omni_mot_model import OmniMoTModel
from cosmos_framework.model.vfm.utils.data_and_condition import GenerationDataClean

pytestmark = [pytest.mark.level(0), pytest.mark.gpus(0)]

SPATIAL, TEMPORAL, CHANNELS = 16, 4, 4
H_PIX, W_PIX = 48, 192
ROWS, COLS = H_PIX // SPATIAL, W_PIX // SPATIAL
FUTURE = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]).reshape(5, 1, 1)
STRIP = dict(
    video_motion_weight_norm="view",
    video_motion_weight_view_layout="strip",
    video_motion_weight_view_slots=3,
    video_motion_weight_view_cell_aspect="4x3",
)
UNION_VIEW = dict(video_motion_weight="anchor_pixel_diff_union_pred", **STRIP)
GT_VIEW = dict(video_motion_weight="anchor_pixel_diff", **STRIP)
N_ITEMS = 14  # per sample: 12 calibration + history + current+future


def _model(encodes: list, **settings) -> OmniMoTModel:
    model = object.__new__(OmniMoTModel)
    model.config = SimpleNamespace(
        rectified_flow_training_config=RectifiedFlowTrainingConfig(normalize_loss_by_active=True, **settings),
        vision_gen=True,
        action_gen=False,
        sound_gen=False,
    )
    model.tokenizer_vision_gen = SimpleNamespace(
        spatial_compression_factor=SPATIAL, temporal_compression_factor=TEMPORAL
    )
    model.tensor_kwargs = {"device": "cpu", "dtype": torch.float32}
    model.tensor_kwargs_fp32 = {"device": "cpu", "dtype": torch.float32}
    model.rectified_flow_video = model.rectified_flow_image = RectifiedFlow(None)
    model.parallel_dims = None

    def encode(state: torch.Tensor) -> torch.Tensor:  # the still-anchor clip is the only encode the hooks may run
        encodes.append(tuple(state.shape))
        frames = (state.shape[-3] - 1) // TEMPORAL + 1
        return torch.zeros(state.shape[0], CHANNELS, frames, state.shape[-2] // SPATIAL, state.shape[-1] // SPATIAL)

    model.encode = encode
    return model


def _sample(seed: int, *, generate: bool = True, history_noised: bool = True, black_slot: int | None = None):
    """Pixels and condition masks of one sample. ``generate=False`` makes the current+future item all-conditioning
    (inverse dynamics). ``history_noised`` leaves one history latent loss-bearing (history masking): it must stay
    unweighted all the same."""
    gen = torch.Generator().manual_seed(seed)
    pixels, masks = [], []
    for _ in range(12):
        pixels.append(torch.rand(1, 3, 5, H_PIX, W_PIX, generator=gen) * 2 - 1)
        masks.append(torch.ones(2, 1, 1))
    pixels.append(torch.rand(1, 3, 25, H_PIX, W_PIX, generator=gen) * 2 - 1)
    history = torch.ones(7, 1, 1)
    if history_noised:
        history[3] = 0.0
    masks.append(history)
    current = torch.full((1, 3, 17, H_PIX, W_PIX), -0.2)
    current[:, :, 5:, 16:32, 16:32] = 1.0  # tp0: an arm-sized block moves in
    current[:, :, 1:, :, 128:] = 0.6  # wrist: the whole view changes (the camera rides on the arm)
    if black_slot is not None:
        current[..., 64 * black_slot : 64 * (black_slot + 1)] = -1.0
    pixels.append(current)
    masks.append(FUTURE.clone() if generate else torch.ones(5, 1, 1))
    return pixels, masks


def _batch(samples: list) -> tuple[GenerationDataClean, list[torch.Tensor]]:
    gen = torch.Generator().manual_seed(7)
    raw, latents, masks = [], [], []
    for pixels, item_masks in samples:
        for video, mask in zip(pixels, item_masks):
            raw.append(video.clone())
            latents.append(torch.randn(1, CHANNELS, mask.shape[0], ROWS, COLS, generator=gen))
            masks.append(mask.clone())
    gdc = GenerationDataClean(
        batch_size=len(samples),
        is_image_batch=False,
        raw_state_vision=raw,
        x0_tokens_vision=latents,
        num_vision_items_per_sample=[len(pixels) for pixels, _ in samples],
    )
    return gdc, masks


def _packed(masks: list[torch.Tensor], tokens: list[torch.Tensor] | None = None) -> PackedSequence:
    vision = ModalityData(
        tokens=list(tokens) if tokens is not None else [],
        condition_mask=list(masks),
        mse_loss_indexes=torch.arange(4),
        sequence_indexes=torch.arange(8),
    )
    packed = PackedSequence(
        vision=vision, text_indexes=torch.arange(2), sequence_length=10, split_lens=[2, 8], attn_modes=["c", "f"]
    )
    packed.to_cuda = lambda: None  # CPU test
    return packed


def _noised(gdc: GenerationDataClean, masks: list[torch.Tensor]) -> SimpleNamespace:
    gen = torch.Generator().manual_seed(11)
    targets = [torch.randn(latent.shape, generator=gen) for latent in gdc.x0_tokens_vision]
    return SimpleNamespace(vt_target_vision=targets, sigmas_vision=[0.7 * (1.0 - mask) for mask in masks])


def _last_items(n_samples: int) -> list[int]:
    return [N_ITEMS * (k + 1) - 1 for k in range(n_samples)]


# ------------------------------------------------------------------------------------------- hooks, off


def test_off_returns_none_before_touching_anything() -> None:
    encodes: list = []
    model = _model(encodes)  # video_motion_weight="none" (the default)
    assert model._video_motion_prepare(None, None) is None  # returns before reading a single input
    gdc, masks = _batch([_sample(0)])
    assert model._video_motion_prepare(gdc, _packed(masks)) is None
    assert encodes == []


def test_model_construction_validates_the_settings_first() -> None:
    for bad in (dict(video_motion_weight="pixel"), {**GT_VIEW, "video_motion_weight_view_slots": 0}):
        config = SimpleNamespace(rectified_flow_training_config=RectifiedFlowTrainingConfig(**bad))
        with pytest.raises(ValueError, match="video_motion_weight"):
            OmniMoTModel(config)  # raises before precision, tokenizers or the network are set up


# ------------------------------------------------------------------------------------------- hooks, on


def test_only_each_samples_last_item_is_weighted() -> None:
    gdc, masks = _batch([_sample(0), _sample(1)])
    packed, noised = _packed(masks), _noised(gdc, masks)
    preds = [target.clone() for target in noised.vt_target_vision]
    for settings, n_encodes in ((GT_VIEW, 0), (UNION_VIEW, 2), (dict(video_motion_weight="anchor_pixel_diff"), 0)):
        encodes: list = []
        model = _model(encodes, **settings)
        prep = model._video_motion_prepare(gdc, packed)
        assert [item["index"] for item in prep["items"]] == _last_items(2)  # masked history stays unweighted
        assert encodes == [(1, 3, 17, H_PIX, W_PIX)] * n_encodes  # one still-anchor encode per weighted item
        assert prep["still_pixel_shapes"] == [(17, H_PIX, W_PIX)] * n_encodes
        weights, logs = model._video_motion_token_weights(prep, preds, gdc, noised, packed)
        assert len(weights) == 2 * N_ITEMS
        for i, weight in enumerate(weights):
            if i not in _last_items(2):
                assert weight is None, i
                continue
            assert weight.shape == (5, ROWS, COLS) and not weight.requires_grad
            torch.testing.assert_close(weight[1:].mean(), torch.tensor(1.0))
            if settings.get("video_motion_weight_norm") == "view":
                for x0 in (0, 4, 8):  # every view averages one on its own
                    torch.testing.assert_close(weight[1:, :, x0 : x0 + 4].mean(), torch.tensor(1.0))
        assert all(value.ndim == 0 and not value.requires_grad and torch.isfinite(value) for value in logs.values())
        assert 1.0 < float(logs["video_motion_weight_max"]) <= 5.0


def test_all_conditioning_items_get_no_weights_and_no_encode() -> None:
    encodes: list = []
    model = _model(encodes, **UNION_VIEW)
    gdc, masks = _batch([_sample(0, generate=False, history_noised=False), _sample(1)])
    packed = _packed(masks)
    prep = model._video_motion_prepare(gdc, packed)
    assert [item["index"] for item in prep["items"]] == [2 * N_ITEMS - 1]  # sample 0 generates no video
    assert len(encodes) == 1
    # A batch with nothing to weight: no encode, every weight None, no log.
    encodes.clear()
    gdc, masks = _batch([_sample(0, generate=False, history_noised=False)])
    prep = model._video_motion_prepare(gdc, _packed(masks))
    assert prep["items"] == [] and encodes == []
    weights, logs = model._video_motion_token_weights(prep, [], gdc, _noised(gdc, masks), _packed(masks))
    assert weights == [None] * N_ITEMS and logs == {}


def test_union_follows_the_prediction_and_ignores_black_slots() -> None:
    gdc, masks = _batch([_sample(0, black_slot=1)])
    last = N_ITEMS - 1
    gdc.x0_tokens_vision[last] = torch.zeros_like(gdc.x0_tokens_vision[last])  # == the fake still-anchor latent
    packed, noised = _packed(masks), _noised(gdc, masks)
    perfect = [target.clone() for target in noised.vt_target_vision]  # x0_hat == x0 == still: no predicted motion
    union_model, gt_model = _model([], **UNION_VIEW), _model([], **GT_VIEW)
    union_prep = union_model._video_motion_prepare(gdc, packed)
    gt_prep = gt_model._video_motion_prepare(gdc, packed)
    assert union_prep["items"][0]["empty"] == [False, True, False]
    union_weights, union_logs = union_model._video_motion_token_weights(union_prep, perfect, gdc, noised, packed)
    gt_weights, gt_logs = gt_model._video_motion_token_weights(gt_prep, perfect, gdc, noised, packed)
    assert torch.equal(union_weights[last], gt_weights[last])
    assert torch.equal(union_logs["video_motion_frac_union"], union_logs["video_motion_frac_gt"])
    assert torch.equal(union_logs["video_motion_frac_gt"], gt_logs["video_motion_frac_gt"])
    assert "video_motion_frac_union" not in gt_logs  # the GT-only mode has no union to log
    # Slot 1 is black: absent from the per-slot logs, exactly one in the weights.
    assert {key for key in union_logs if "_s" in key} == {
        f"video_motion_frac_{kind}_s{k}" for kind in ("gt", "union") for k in (0, 2)
    }
    assert torch.equal(union_weights[last][:, :, 4:8], torch.ones(5, ROWS, 4))
    # A prediction moving where the ground truth is still (a tp0 background cell) and inside the black slot.
    moving = [pred.clone() for pred in perfect]
    change = torch.zeros(1, CHANNELS, 5, ROWS, COLS)
    change[:, :, 2, 0, 3] = 0.4  # x0_hat departs from the still latent by the full pred threshold
    change[:, :, 1:, :, 4:8] = 0.4  # hallucinated motion in the black slot
    moving[last] = perfect[last] - change / 0.7  # sigma 0.7: pred = target - change / sigma
    weights, logs = union_model._video_motion_token_weights(union_prep, moving, gdc, noised, packed)
    assert weights[last][2, 0, 3] > gt_weights[last][2, 0, 3]  # lifted off the floor
    assert torch.equal(weights[last][:, :, 4:8], torch.ones(5, ROWS, 4))  # never read inside a black slot
    torch.testing.assert_close(weights[last][1:, :, 0:4].mean(), torch.tensor(1.0))
    assert logs["video_motion_frac_union_s0"] > logs["video_motion_frac_gt_s0"]


# ------------------------------------------------------------------------------------------- _compute_losses


def _loss_inputs(seed: int = 3):
    gdc, masks = _batch([_sample(seed), _sample(seed + 1)])
    noised = _noised(gdc, masks)
    gen = torch.Generator().manual_seed(seed)
    preds = [target + 0.3 * torch.randn(target.shape, generator=gen) for target in noised.vt_target_vision]
    preds = [pred * (1.0 - mask) for pred, mask in zip(preds, masks)]  # zero on clean frames, like the network
    return dict(
        out_net={"preds_vision": preds},
        data_batch_packed=_packed(masks, tokens=gdc.x0_tokens_vision),
        gen_data_noised=noised,
        timesteps=torch.full((len(masks), 1), 700.0),
        is_image_batch=False,
    )


def test_compute_losses_none_is_bitwise_and_weights_log_the_unweighted_loss() -> None:
    model = _model([])
    inputs = _loss_inputs()
    plain_loss, plain = model._compute_losses(**inputs)
    none_loss, none = model._compute_losses(**inputs, vision_token_weight=None)
    assert torch.equal(none_loss, plain_loss) and none.keys() == plain.keys()
    assert all(torch.equal(none[key], plain[key]) for key in plain)
    assert "flow_matching_loss_vision_unweighted" not in plain
    n_items = len(inputs["out_net"]["preds_vision"])
    weights: list = [None] * n_items
    for i in _last_items(2):
        weights[i] = torch.ones(5, ROWS, COLS)
        weights[i][1:, 1, 1] = 4.0
    weighted_loss, weighted = model._compute_losses(**inputs, vision_token_weight=weights)
    assert not torch.equal(weighted_loss, plain_loss)
    assert torch.equal(weighted["flow_matching_loss_vision_unweighted"], plain["flow_matching_loss_vision"])
    assert not weighted["flow_matching_loss_vision_unweighted"].requires_grad
    # Uniform weights (or none at all) keep the optimized loss bitwise.
    for uniform in ([None] * n_items, [None if w is None else torch.ones_like(w) for w in weights]):
        loss, logs = model._compute_losses(**inputs, vision_token_weight=uniform)
        assert torch.equal(loss, plain_loss)
        assert torch.equal(logs["flow_matching_loss_vision_unweighted"], plain["flow_matching_loss_vision"])


# ------------------------------------------------------------------------------------------- training_step


def _training_step(monkeypatch, encodes: list, samples: list, **settings):
    """The real ``training_step`` with data loading, packing and the forward stubbed (deterministic, CPU)."""
    model = _model(encodes, **settings)
    model.input_video_key, model.input_image_key = "video", "images"
    seen = {}
    monkeypatch.setattr(
        omni_mot_model,
        "build_sequence_plans_from_data_batch",
        lambda **kwargs: [SimpleNamespace(has_action=False, has_sound=False) for _ in samples],
    )
    model._update_train_stats = lambda data_batch: None
    model._maybe_apply_distill_pairing = lambda data_batch, iteration: False
    model._load_and_tokenize_text_data = lambda data_batch, iteration: [[1, 2] for _ in samples]

    def get_data(data_batch, iteration=1):
        gdc, seen["masks"] = _batch(samples)
        return gdc

    model.get_data_and_condition = get_data
    model._get_train_noise_level_vision = lambda batch_size, **kwargs: (
        torch.full((batch_size, 1), 700.0),
        torch.full((batch_size, 1), 0.7),
    )
    model._pack_input_sequence = lambda plans, text, gdc, timesteps, **kwargs: _packed(seen["masks"])
    model.denoise = lambda data_batch_packed, **kwargs: {
        "preds_vision": [0.5 * tokens for tokens in data_batch_packed.vision.tokens]
    }
    compute_losses = model._compute_losses

    def spy(**kwargs):
        seen["vision_token_weight"] = kwargs.get("vision_token_weight", "absent")
        loss, logs = compute_losses(**kwargs)
        without = {key: value for key, value in kwargs.items() if key != "vision_token_weight"}
        seen["loss_without_kwarg"] = compute_losses(**without)[0]
        return loss, logs

    model._compute_losses = spy
    torch.manual_seed(0)  # the noise draw
    output, loss = OmniMoTModel.training_step(model, {}, iteration=1)
    return output, loss, seen


def test_training_step_off_is_unchanged(monkeypatch) -> None:
    encodes: list = []
    samples = [_sample(0), _sample(1)]
    output, loss, seen = _training_step(monkeypatch, encodes, samples)
    assert encodes == []  # no still-anchor encode
    assert seen["vision_token_weight"] is None
    assert torch.equal(loss, seen["loss_without_kwarg"])  # bitwise the unweighted loss path
    assert not any(key.startswith("video_motion_") for key in output)
    assert "flow_matching_loss_vision_unweighted" not in output
    assert output["vae_pixel_shapes"] == [tuple(video.shape[-3:]) for pixels, _ in samples for video in pixels]


def test_training_step_union_view_weights_the_loss_and_logs_the_unweighted_one(monkeypatch) -> None:
    samples = [_sample(0), _sample(1, black_slot=1)]
    base, base_loss, _ = _training_step(monkeypatch, [], samples)
    encodes: list = []
    output, loss, seen = _training_step(monkeypatch, encodes, samples, **UNION_VIEW)
    assert encodes == [(1, 3, 17, H_PIX, W_PIX)] * 2  # one still-anchor encode per sample
    weights = seen["vision_token_weight"]
    assert [i for i, weight in enumerate(weights) if weight is not None] == _last_items(2)
    assert not torch.equal(loss, base_loss)  # the optimized loss is the weighted one ...
    assert torch.equal(output["flow_matching_loss_vision_unweighted"], base["flow_matching_loss_vision"])  # ... only
    assert {key for key in output if key.startswith("video_motion_")} == {
        "video_motion_frac_gt",
        "video_motion_frac_union",
        "video_motion_weight_max",
        *(f"video_motion_frac_{kind}_s{k}" for kind in ("gt", "union") for k in range(3)),
    }
    assert output["vae_pixel_shapes"] == base["vae_pixel_shapes"] + [(17, H_PIX, W_PIX)] * 2  # MFU counts the encodes
    assert torch.isfinite(loss)


def test_training_step_floor_one_is_bitwise_the_unweighted_run(monkeypatch) -> None:
    samples = [_sample(0), _sample(1)]
    base, base_loss, _ = _training_step(monkeypatch, [], samples)
    for settings in (dict(video_motion_weight="anchor_pixel_diff"), GT_VIEW):
        encodes: list = []
        output, loss, _ = _training_step(monkeypatch, encodes, samples, **settings, video_motion_weight_floor=1.0)
        assert encodes == []  # the ground-truth-only mode never encodes
        assert torch.equal(loss, base_loss)
        assert torch.equal(output["flow_matching_loss_vision"], base["flow_matching_loss_vision"])
        assert torch.equal(output["flow_matching_loss_vision_unweighted"], base["flow_matching_loss_vision"])
        assert 0.0 < float(output["video_motion_frac_gt"]) < 1.0
