# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU tests for ``use_und_k_norm_for_gen`` (Cosmos3-Edge) in ``PackedAttentionMoT``.

The generation queries of an Edge layer attend to ``RoPE(k_norm_und_for_gen(k_und))``
(RMSNorm applied before RoPE) while the understanding queries keep ``RoPE(k_und)``
(diffusers ``Cosmos3AttnProcessor``, ``transformer_cosmos3.py``).  The fused GPU
attention kernels are replaced by a per-segment CPU reference so the two-way packing
path runs unchanged on CPU.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import cosmos_framework.model.vfm.mot.attention as mot_attn
from cosmos_framework.data.vfm.sequence_packing import (
    factored_from_joint_sequence,
    from_joint,
    from_mode_splits,
    from_und_gen_splits,
    get_all_seq,
    get_causal_seq,
    get_full_only_seq,
    get_gen_seq,
    get_und_seq,
)
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.vfm.mot.attention import SplitInfo, dispatch_attention
from cosmos_framework.model.vfm.mot.parallelize_unified_mot import ContextParallelDispatch, apply_cp
from cosmos_framework.model.vfm.mot.unified_mot import (
    LayerTypes,
    Nemotron3DenseVLMoTConfig,
    Nemotron3DenseVLTextForCausalLM,
    PackedAttentionMoT,
    Qwen3VLMoTConfig,
    Qwen3VLTextForCausalLM,
)

_VLM_DIR = Path(__file__).resolve().parents[1] / "vlm"  # cosmos_framework/model/vfm/vlm (cwd-independent)
_NEMOTRON_JSON = str(_VLM_DIR / "nemotron_3_dense_vl" / "configs" / "Nemotron-2B-Dense-VL.json")
_QWEN_JSON = str(_VLM_DIR / "qwen3_vl" / "configs" / "Qwen3-VL-2B-Instruct.json")
# head_dim 32 -> 16 rotary frequencies, split T/H/W = 6/5/5 (same proportions as Edge's 24/20/20).
_TINY = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
)
# Two packed samples: [und 5 | gen 7], [und 3 | gen 6].
_SPLIT_LENS = [5, 7, 3, 6]
_ATTN_MODES = ["causal", "full", "causal", "full"]
_SAMPLE_LENS = [12, 9]
_SAMPLES = [(0, 5, 7), (12, 3, 6)]  # (start, n_und, n_gen)


def _cpu_varlen_attention(
    query,
    key,
    value,
    cumulative_seqlen_Q=None,
    cumulative_seqlen_KV=None,
    max_seqlen_Q=None,
    max_seqlen_KV=None,
    is_causal=False,
    causal_type=None,
    scale=None,
    return_lse=False,
    **_unused,
):
    """Per-segment CPU stand-in for ``cosmos_framework.model.attention.attention`` (varlen + GQA)."""
    del max_seqlen_Q, max_seqlen_KV, causal_type  # equal-length causal segments: TopLeft == DontCare
    assert not return_lse
    q, k, v = query[0], key[0], value[0]  # [N_q,H,D], [N_kv,H_kv,D], [N_kv,H_kv,D]
    groups = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)
    cq, ck = cumulative_seqlen_Q.tolist(), cumulative_seqlen_KV.tolist()
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    out = q.new_zeros(q.shape[0], q.shape[1], v.shape[-1])
    for i in range(len(cq) - 1):
        qi, ki, vi = q[cq[i] : cq[i + 1]], k[ck[i] : ck[i + 1]], v[ck[i] : ck[i + 1]]
        s = torch.einsum("qhd,khd->hqk", qi, ki) * scale  # [H,q,k]
        if is_causal:
            s = s.masked_fill(torch.ones(s.shape[-2:], dtype=torch.bool).triu(1), float("-inf"))
        out[cq[i] : cq[i + 1]] = torch.einsum("hqk,khd->qhd", s.softmax(-1), vi)
    return out.unsqueeze(0)


@pytest.fixture(autouse=True)
def _cpu_attention(monkeypatch):
    monkeypatch.setattr(mot_attn, "attention", _cpu_varlen_attention)


def _build_lm(family: str, *, qk_norm_for_text: bool, use_und_k_norm_for_gen: bool, seed: int = 0):
    torch.manual_seed(seed)
    if family == "nemotron":
        cfg = Nemotron3DenseVLMoTConfig.from_json_file(_NEMOTRON_JSON)
        cfg.text_config_overrides = dict(_TINY, vocab_size=128, mrope_section=[6, 5, 5])
        lm_cls = Nemotron3DenseVLTextForCausalLM
    else:
        cfg = Qwen3VLMoTConfig.from_json_file(_QWEN_JSON)
        rope_scaling = dict(mrope_interleaved=True, mrope_section=[6, 5, 5], rope_type="default")
        cfg.text_config_overrides = dict(_TINY, vocab_size=128, rope_scaling=rope_scaling)
        lm_cls = Qwen3VLTextForCausalLM
    # Same post-construction ``setattr`` flow as ``create_vlm_config``.
    cfg.qk_norm_for_text = qk_norm_for_text
    cfg.use_und_k_norm_for_gen = use_und_k_norm_for_gen
    lm = lm_cls(cfg).float()
    with torch.no_grad():
        for p in lm.parameters():
            if p.ndim > 1:
                torch.nn.init.normal_(p, std=0.05)
            else:  # norm weights: keep them away from the all-ones init so they actually matter
                torch.nn.init.uniform_(p, 0.5, 1.5)
    return lm


def _packed_inputs(lm, seed: int = 1):
    """Packed hidden states, mRoPE cos/sin (joint + packed), split mask and [3,N] position ids."""
    g = torch.Generator().manual_seed(seed)
    hidden = lm.model.config.hidden_size
    n = sum(_SAMPLE_LENS)
    und_idx = torch.tensor([i for s, nu, _ in _SAMPLES for i in range(s, s + nu)])
    gen_idx = torch.tensor([i for s, nu, ng in _SAMPLES for i in range(s + nu, s + nu + ng)])
    x = torch.randn(n, hidden, generator=g)
    pos_t = torch.randint(0, 50, (n,), generator=g)
    pos_h, pos_w = torch.randint(0, 8, (n,), generator=g), torch.randint(0, 8, (n,), generator=g)
    pos = torch.stack([pos_t, pos_h, pos_w])  # [3,N] mRoPE (T,H,W) ids
    cos, sin = lm.model.rotary_emb(torch.empty(0), position_ids=pos.unsqueeze(1))  # [1,N,head_dim]
    cos, sin = cos[0], sin[0]
    pack = factored_from_joint_sequence(x, _ATTN_MODES, _SPLIT_LENS, _SAMPLE_LENS, und_idx, gen_idx)
    pe = (from_joint(cos, pack), from_joint(sin, pack))
    mask = SplitInfo(split_lens=_SPLIT_LENS, attn_modes=_ATTN_MODES, sample_lens=_SAMPLE_LENS, actual_len=n)
    return x, cos, sin, pack, pe, mask, pos


# ---- frozen copy of the pre-``use_und_k_norm_for_gen`` forward (shared und keys for both pathways) ----
def _pre_change_two_way_attention(packed_query_states, packed_key_states, packed_value_states):
    causal_q, causal_q_offsets = get_causal_seq(packed_query_states)
    causal_k, causal_k_offsets = get_causal_seq(packed_key_states)
    causal_v, _ = get_causal_seq(packed_value_states)
    full_q, full_q_offsets = get_full_only_seq(packed_query_states)
    use_dont_care_mask = causal_q_offsets is causal_k_offsets
    causal_out = (
        mot_attn.attention(
            causal_q.unsqueeze(0),
            causal_k.unsqueeze(0),
            causal_v.unsqueeze(0),
            cumulative_seqlen_Q=causal_q_offsets,
            cumulative_seqlen_KV=causal_k_offsets,
            max_seqlen_Q=packed_query_states["max_causal_len"],
            max_seqlen_KV=packed_query_states["max_causal_len"],
            is_causal=True,
            causal_type=CausalType.DontCare if use_dont_care_mask else CausalType.TopLeft,
        )
        .squeeze(0)
        .flatten(-2, -1)
    )
    full_out = (
        mot_attn.attention(
            full_q.unsqueeze(0),
            get_all_seq(packed_key_states).unsqueeze(0),
            get_all_seq(packed_value_states).unsqueeze(0),
            cumulative_seqlen_Q=full_q_offsets,
            cumulative_seqlen_KV=packed_query_states["sample_offsets"],
            max_seqlen_Q=packed_query_states["max_full_len"],
            max_seqlen_KV=packed_query_states["max_sample_len"],
        )
        .squeeze(0)
        .flatten(-2, -1)
    )
    return from_mode_splits(causal_out, full_out, packed_query_states)


def _pre_change_attention_forward(attn, pack, packed_position_embeddings):
    q_und = attn.q_proj(get_und_seq(pack)).view(-1, attn.num_attention_heads, attn.head_dim)
    k_und = attn.k_proj(get_und_seq(pack)).view(-1, attn.num_key_value_heads, attn.head_dim)
    v_und = attn.v_proj(get_und_seq(pack)).view(-1, attn.num_key_value_heads, attn.head_dim)
    q_gen = attn.q_proj_moe_gen(get_gen_seq(pack)).view(-1, attn.num_attention_heads, attn.head_dim)
    k_gen = attn.k_proj_moe_gen(get_gen_seq(pack)).view(-1, attn.num_key_value_heads, attn.head_dim)
    v_gen = attn.v_proj_moe_gen(get_gen_seq(pack)).view(-1, attn.num_key_value_heads, attn.head_dim)
    q_und, k_und = attn.q_norm(q_und), attn.k_norm(k_und)
    q_gen, k_gen = attn.q_norm_moe_gen(q_gen), attn.k_norm_moe_gen(k_gen)
    cos, sin = packed_position_embeddings
    q_und_, k_und_ = attn._apply_rotary_pos_emb(q_und, k_und, get_und_seq(cos), get_und_seq(sin), unsqueeze_dim=1)
    q_gen_, k_gen_ = attn._apply_rotary_pos_emb(q_gen, k_gen, get_gen_seq(cos), get_gen_seq(sin), unsqueeze_dim=1)
    out = _pre_change_two_way_attention(
        from_und_gen_splits(q_und_, q_gen_, pack),
        from_und_gen_splits(k_und_, k_gen_, pack),
        from_und_gen_splits(v_und, v_gen, pack),
    )
    return from_und_gen_splits(attn.o_proj(get_und_seq(out)), attn.o_proj_moe_gen(get_gen_seq(out)), pack)


# ---- diffusers-style per-sample reference (Cosmos3AttnProcessor), written against raw tensors ----
def _rms(x, weight, eps):
    xf = x.float()
    return (weight.float() * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))).to(x.dtype)


def _rope(x, cos, sin):
    half = x.shape[-1] // 2
    return x * cos.unsqueeze(1) + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin.unsqueeze(1)


def _sdpa(q, k, v, causal):
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
    out = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=causal)
    return out.transpose(0, 1).flatten(-2)


def _diffusers_reference(attn, x, cos, sin):
    eps = attn.config.rms_norm_eps
    h, hkv, d = attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim
    und_out, gen_out = [], []
    for s0, nu, ng in _SAMPLES:
        u, g = x[s0 : s0 + nu], x[s0 + nu : s0 + nu + ng]
        cu, su = cos[s0 : s0 + nu], sin[s0 : s0 + nu]
        cg, sg = cos[s0 + nu : s0 + nu + ng], sin[s0 + nu : s0 + nu + ng]
        q_und, k_und = attn.q_proj(u).view(-1, h, d), attn.k_proj(u).view(-1, hkv, d)  # norm_q/norm_k: Identity
        v_und = attn.v_proj(u).view(-1, hkv, d)
        k_und_for_gen = _rms(k_und, attn.k_norm_und_for_gen.weight, eps)
        q_gen = _rms(attn.q_proj_moe_gen(g).view(-1, h, d), attn.q_norm_moe_gen.weight, eps)
        k_gen = _rms(attn.k_proj_moe_gen(g).view(-1, hkv, d), attn.k_norm_moe_gen.weight, eps)
        v_gen = attn.v_proj_moe_gen(g).view(-1, hkv, d)
        q_und, k_und, k_und_for_gen = _rope(q_und, cu, su), _rope(k_und, cu, su), _rope(k_und_for_gen, cu, su)
        q_gen, k_gen = _rope(q_gen, cg, sg), _rope(k_gen, cg, sg)
        und_out.append(attn.o_proj(_sdpa(q_und, k_und, v_und, causal=True)))
        all_k, all_v = torch.cat([k_und_for_gen, k_gen]), torch.cat([v_und, v_gen])
        gen_out.append(attn.o_proj_moe_gen(_sdpa(q_gen, all_k, all_v, causal=False)))
    return torch.cat(und_out), torch.cat(gen_out)


# ------------------------------------------------------------------------------------------------
@pytest.mark.L0
@pytest.mark.parametrize(
    "family,qk_norm_for_text", [("nemotron", False), ("nemotron", True), ("qwen3_vl", True), ("qwen3_vl", False)]
)
def test_flag_off_adds_nothing_and_is_bit_identical(family, qk_norm_for_text):
    lm = _build_lm(family, qk_norm_for_text=qk_norm_for_text, use_und_k_norm_for_gen=False)
    assert not any("k_norm_und_for_gen" in k for k in lm.state_dict())
    assert all(layer.self_attn.k_norm_und_for_gen is None for layer in lm.model.layers)
    _, _, _, pack, pe, mask, _ = _packed_inputs(lm)
    attn = lm.model.layers[1].self_attn
    with torch.no_grad():
        out, kv_to_store = attn(pack, mask, pe)
        ref = _pre_change_attention_forward(attn, pack, pe)
    assert kv_to_store is None
    assert torch.equal(get_und_seq(out), get_und_seq(ref))
    assert torch.equal(get_gen_seq(out), get_gen_seq(ref))


@pytest.mark.L0
def test_flag_on_matches_diffusers_reference():
    lm = _build_lm("nemotron", qk_norm_for_text=False, use_und_k_norm_for_gen=True)
    n_layers = len(lm.model.layers)
    knorm_keys = sorted(k for k in lm.state_dict() if "k_norm_und_for_gen" in k)
    assert knorm_keys == sorted(f"model.layers.{i}.self_attn.k_norm_und_for_gen.weight" for i in range(n_layers))
    attn = lm.model.layers[2].self_attn
    assert attn.k_norm_und_for_gen.weight.shape == (attn.head_dim,)
    x, cos, sin, pack, pe, mask, _ = _packed_inputs(lm)
    with torch.no_grad():
        out, _ = attn(pack, mask, pe)
        ref_und, ref_gen = _diffusers_reference(attn, x, cos, sin)
    torch.testing.assert_close(get_und_seq(out), ref_und, atol=1e-5, rtol=0)
    torch.testing.assert_close(get_gen_seq(out), ref_gen, atol=1e-5, rtol=0)

    # Same weights with the gen-side k-norm dropped: und output is bit-identical (und queries never
    # see the normalised keys), gen output moves -- i.e. the norm is load-bearing.
    plain = PackedAttentionMoT(
        attn.config,
        layer_idx=2,
        layer_types=LayerTypes("nemotron_dense"),
        qk_norm_for_text=False,
        qk_norm_for_diffusion=True,
    )
    missing, unexpected = plain.load_state_dict(attn.state_dict(), strict=False)
    assert missing == [] and unexpected == ["k_norm_und_for_gen.weight"]
    with torch.no_grad():
        out_plain, _ = plain(pack, mask, pe)
    assert torch.equal(get_und_seq(out_plain), get_und_seq(out))
    rel = (get_gen_seq(out_plain) - ref_gen).norm() / ref_gen.norm()
    assert rel > 1e-3, f"k_norm_und_for_gen had no effect on the gen output (rel diff {rel:.2e})"


@pytest.mark.L0
def test_flag_on_backward_reaches_k_norm():
    lm = _build_lm("nemotron", qk_norm_for_text=False, use_und_k_norm_for_gen=True)
    attn = lm.model.layers[0].self_attn
    _, _, _, pack, pe, mask, _ = _packed_inputs(lm)
    out, _ = attn(pack, mask, pe)
    get_gen_seq(out).square().sum().backward()
    grad = attn.k_norm_und_for_gen.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.L0
def test_flag_on_full_stack_only_moves_the_gen_tower():
    """Whole ``_impl_forward`` (all layers + final norms): und tokens never attend to gen tokens and und
    queries keep the raw keys, so the und output is bit-identical with/without the gen-side k-norm."""
    lm_on = _build_lm("nemotron", qk_norm_for_text=False, use_und_k_norm_for_gen=True)
    lm_off = _build_lm("nemotron", qk_norm_for_text=False, use_und_k_norm_for_gen=False)
    missing, unexpected = lm_off.load_state_dict(lm_on.state_dict(), strict=False)
    assert missing == [] and sorted(unexpected) == sorted(k for k in lm_on.state_dict() if "k_norm_und_for_gen" in k)
    x, _, _, _, _, mask, pos = _packed_inputs(lm_on)
    und_idx = torch.tensor([i for s, nu, _ in _SAMPLES for i in range(s, s + nu)])
    gen_idx = torch.tensor([i for s, nu, ng in _SAMPLES for i in range(s + nu, s + nu + ng)])
    outs = {}
    with torch.no_grad():
        for name, lm in (("on", lm_on), ("off", lm_off)):
            pack = factored_from_joint_sequence(x, _ATTN_MODES, _SPLIT_LENS, _SAMPLE_LENS, und_idx, gen_idx)
            outs[name], lbl = lm(pack=pack, attention_mask=mask, position_ids=pos)
            assert lbl == {}
    assert torch.isfinite(get_gen_seq(outs["on"])).all()
    assert torch.equal(get_und_seq(outs["on"]), get_und_seq(outs["off"]))
    rel = (get_gen_seq(outs["on"]) - get_gen_seq(outs["off"])).norm() / get_gen_seq(outs["off"]).norm()
    assert rel > 1e-3, f"k_norm_und_for_gen had no effect on the stack's gen output (rel diff {rel:.2e})"


@pytest.mark.L0
def test_flag_on_requires_qk_norm_for_text_false():
    with pytest.raises(ValueError, match="qk_norm_for_text=False"):
        _build_lm("nemotron", qk_norm_for_text=True, use_und_k_norm_for_gen=True)
    with pytest.raises(ValueError, match="qk_norm_for_text=False"):
        _build_lm("qwen3_vl", qk_norm_for_text=True, use_und_k_norm_for_gen=True)


@pytest.mark.L0
def test_mot_config_flag_defaults_off():
    cfg = Nemotron3DenseVLMoTConfig.from_json_file(_NEMOTRON_JSON)
    assert cfg.use_und_k_norm_for_gen is False
    assert Nemotron3DenseVLMoTConfig(cfg.config_dict, use_und_k_norm_for_gen=True).use_und_k_norm_for_gen is True


@pytest.mark.L0
def test_diffusers_key_maps_to_module_state_dict_key():
    from cosmos_framework.inference.model import _diffusers_to_net_key

    lm = _build_lm("nemotron", qk_norm_for_text=False, use_und_k_norm_for_gen=True)
    # ``Cosmos3VFMNetwork`` registers the causal LM as ``language_model``.
    net_keys = {f"language_model.{k}" for k in lm.state_dict()}
    mapped = _diffusers_to_net_key("layers.3.self_attn.k_norm_und_for_gen.weight", "transformer/x")
    assert mapped == "language_model.model.layers.3.self_attn.k_norm_und_for_gen.weight"
    assert mapped in net_keys


@pytest.mark.L0
def test_unsupported_paths_raise():
    lm = _build_lm("nemotron", qk_norm_for_text=False, use_und_k_norm_for_gen=True)
    attn = lm.model.layers[0].self_attn
    _, _, _, pack, pe, mask, _ = _packed_inputs(lm)

    # Memory-augmented (KV-cache) attention.
    with pytest.raises(NotImplementedError, match="memory"):
        attn(pack, mask, pe, memory_value=object())

    # three_way and flex dispatch.
    three_way = SplitInfo(
        split_lens=_SPLIT_LENS,
        attn_modes=_ATTN_MODES,
        sample_lens=_SAMPLE_LENS,
        actual_len=sum(_SAMPLE_LENS),
        is_three_way=True,
    )
    with pytest.raises(NotImplementedError, match="three_way"):
        attn(pack, three_way, pe)
    with pytest.raises(NotImplementedError, match="flex"):
        dispatch_attention(pack, pack, pack, object(), packed_key_states_for_gen=pack)

    # Context parallelism: refused both at parallelize time and by the CP dispatch wrapper.
    with pytest.raises(NotImplementedError, match="context parallelism"):
        apply_cp(lm, SimpleNamespace(cp_mesh=None))
    with pytest.raises(NotImplementedError, match="context parallelism"):
        ContextParallelDispatch(cp_mesh=None)(pack, pack, pack, mask, packed_key_states_for_gen=pack)

    # The flag-off model still parallelizes (apply_cp only wraps the dispatch function).
    lm_off = _build_lm("nemotron", qk_norm_for_text=False, use_und_k_norm_for_gen=False)
    apply_cp(lm_off, SimpleNamespace(cp_mesh=None))
    assert isinstance(lm_off.model.layers[0].self_attn.dispatch_attention_fn, ContextParallelDispatch)
