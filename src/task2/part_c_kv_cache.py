"""Part C: Pretrained KV-cache compression (C1-C5) and packed encode/decode microbenchmarks."""

from __future__ import annotations

import copy
import gzip
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from src.task1.quantization import pack_uint_values, unpack_uint_values
from .config import (
    KV_BOOTSTRAP_RESAMPLES,
    KV_GROUP_SIZE,
    KV_MAX_NEW_TOKENS,
    KV_MICROBENCH_BATCHES,
    KV_MICROBENCH_LENGTHS,
    KV_MICROBENCH_REPS,
    KV_MICROBENCH_WARMUP,
    KV_RECENT_TOKENS,
    KV_SINK_TOKENS,
    PART_C_MODEL_ID,
    SEED,
)


def load_kv_cases(data_root: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    path = data_root / "data" / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if limit is not None:
        rows = rows[:limit]
    return rows


def extract_five_digit_code(text: str) -> Optional[str]:
    """Deterministic 5-digit answer extractor."""
    s = text.strip()
    if len(s) == 5 and s.isdigit():
        return s
    m = re.search(r"\b(\d{5})\b", s)
    return m.group(1) if m else None


def get_cache_kv(cache: DynamicCache, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers") and len(cache.layers) > layer_idx:
        return cache.layers[layer_idx].keys, cache.layers[layer_idx].values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


def build_dynamic_cache(kv_list: List[Tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    cache = DynamicCache()
    for l_idx, (k, v) in enumerate(kv_list):
        cache.update(k, v, l_idx)
    return cache


def compute_kv_budget_bytes(
    L: int, n_layers: int, h_kv: int, d_h: int, bits: int = 4, group_size: int = KV_GROUP_SIZE
) -> Tuple[int, int]:
    """Exact M_b(L) and M_16(L) from the PA4 specification."""
    n_channels = 2 * n_layers * h_kv * d_h
    n_groups = L // group_size
    rem = L % group_size
    bytes_per_channel_b = n_groups * ((group_size * bits) // 8 + 4) + 2 * rem
    return n_channels * bytes_per_channel_b, 4 * n_layers * h_kv * d_h * L


def max_eviction_positions_for_budget(
    L: int, budget_bytes: int, n_layers: int, h_kv: int, d_h: int
) -> Tuple[int, int]:
    """Largest legal FP16 position count k <= L per (layer, kv_head) whose bytes <= budget_bytes.

    Each position per (layer, kv_head) stores FP16 K+V (4*d_h bytes) + uint16 rotary index (2 bytes).
    """
    bytes_per_pos = n_layers * h_kv * (4 * d_h + 2)
    k = min(L, budget_bytes // bytes_per_pos)
    return int(k), int(k * bytes_per_pos)


def compute_hybrid_bytes(
    k_fp16: int, L: int, n_layers: int, h_kv: int, d_h: int, group_size: int = KV_GROUP_SIZE
) -> int:
    """Exact serialized bytes for C4 hybrid (k_fp16 FP16 + L_low channel-K/token-V INT2 + uint16 indices)."""
    L_low = L - k_fp16
    n_groups = L_low // group_size
    rem = L_low % group_size
    # FP16 positions + trailing INT2 residual
    fp16_bytes = (k_fp16 + rem) * n_layers * h_kv * (4 * d_h)
    # Complete 64-token INT2 groups: (64*2/8 + 4) = 20 bytes per channel per group
    int2_bytes = n_groups * 20 * (2 * n_layers * h_kv * d_h)
    # uint16 original position IDs for every stored token per (layer, kv_head)
    idx_bytes = L * n_layers * h_kv * 2
    return int(fp16_bytes + int2_bytes + idx_bytes)


def max_hybrid_fp16_positions_for_budget(
    L: int, budget_bytes: int, n_layers: int, h_kv: int, d_h: int
) -> Tuple[int, int]:
    """Largest legal FP16 position count k_fp16 >= 72 whose hybrid serialized bytes <= budget_bytes."""
    for k in range(L, KV_SINK_TOKENS + KV_RECENT_TOKENS - 1, -1):
        b = compute_hybrid_bytes(k, L, n_layers, h_kv, d_h)
        if b <= budget_bytes:
            return k, b
    raise RuntimeError(f"Budget {budget_bytes} too small for hybrid safeguards at L={L}")


_FP16_MIN_SCALE = 2.0 ** -24  # smallest positive FP16 (subnormal); only used for all-zero groups
_ZP_MAX_ABS = 1024.0           # |z| bound: integers up to 2048 are exact in FP16

# Diagnostics accumulated across calls (reset/read by evaluate_policy_on_case).
QUANT_DIAG: Dict[str, int] = {"groups": 0, "scale_floor_active": 0}


def reset_quant_diag() -> None:
    QUANT_DIAG["groups"] = 0
    QUANT_DIAG["scale_floor_active"] = 0


def _zp_quantize(xg: torch.Tensor, bits: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric integer-zero-point quantizer over the last dim of `xg` (one group per row).

    Metadata per group (4 bytes): FP16 scale s and FP16 integer zero-point z (the "offset").
        s = max((max - min) / (2^b - 1), max(|min|, |max|) / 1024)
        z = round(-min / s)                      (NOT clamped to [0, 2^b - 1])
        q = clip(round(x / s) + z, 0, 2^b - 1),  x_hat = s * (q - z)
    The grid is aligned with zero for every group, so near-zero values in outlier-dominated
    token-wise groups are represented as well as with a clamped zero-point, while channel-wise groups
    that do not straddle zero (large per-channel key offsets) are no longer saturated. The scale
    floor keeps |z| <= 1024 so z is exactly representable in FP16; it only activates when a group's
    range is below ~1.5% of its magnitude, where the error stays at FP16 rounding level.
    """
    qmax = float((1 << bits) - 1)
    xmin = xg.amin(dim=-1, keepdim=True)
    xmax = xg.amax(dim=-1, keepdim=True)
    s_range = (xmax - xmin) / qmax
    s_floor = torch.maximum(xmin.abs(), xmax.abs()) / _ZP_MAX_ABS
    scale = torch.maximum(s_range, s_floor).to(torch.float16).clamp(min=_FP16_MIN_SCALE)
    zp = torch.round(-xmin / scale.float()).to(torch.float16)
    q = torch.clamp(torch.round(xg / scale.float()) + zp.float(), 0.0, qmax).to(torch.int32)
    QUANT_DIAG["groups"] += int(scale.numel())
    QUANT_DIAG["scale_floor_active"] += int((s_floor > s_range).sum())
    return q, scale, zp


def _zp_dequantize(q: torch.Tensor, scale: torch.Tensor, zp: torch.Tensor) -> torch.Tensor:
    return (scale.float() * (q.float() - zp.float())).to(torch.float16)


def quantize_kv_tensors(
    k: torch.Tensor,
    v: torch.Tensor,
    bits: int,
    layout: str,
    group_size: int = KV_GROUP_SIZE,
    verify_packing: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Quantize complete 64-token prefix of K, V ([B, H_kv, L, D]) leaving L % 64 trailing FP16.

    layout in {"tokenwise", "kivi"}:
      - tokenwise: K and V grouped along head_dim (D)
      - kivi: K grouped along token axis (chunks of 64), V grouped along head_dim (D)
    Returns (k_hat_fp16, v_hat_fp16, realized_bytes_without_batch_factor_if_B1).
    """
    assert layout in ("tokenwise", "kivi")
    B, H_kv, L, D = k.shape
    L_grp = (L // group_size) * group_size
    rem = L - L_grp
    if L_grp == 0:
        return k.clone(), v.clone(), B * H_kv * L * 2 * D * 2

    def _q_deq_last_dim(x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        # Quantize along last axis in groups of `group_size` (integer zero-point convention)
        orig_shape = x.shape
        n_g = orig_shape[-1] // group_size
        xg = x.float().view(*orig_shape[:-1], n_g, group_size)
        q, scale, offset = _zp_quantize(xg, bits)
        if verify_packing:
            packed = pack_uint_values(q, bits)
            assert torch.equal(unpack_uint_values(packed, bits, q.numel()).view_as(q), q)
        x_hat = _zp_dequantize(q, scale, offset).view(*orig_shape)
        bytes_used = q.numel() * bits // 8 + (q.numel() // group_size) * 4
        return x_hat, bytes_used

    # Value is always token-wise (along D)
    v_prefix = v[:, :, :L_grp, :]
    v_hat_prefix, v_bytes = _q_deq_last_dim(v_prefix)

    # Key depends on layout
    k_prefix = k[:, :, :L_grp, :]
    if layout == "tokenwise":
        k_hat_prefix, k_bytes = _q_deq_last_dim(k_prefix)
    else:
        # Channel-wise K: group along token axis (chunks of 64 tokens per channel)
        n_tgrp = L_grp // group_size
        kt = k_prefix.view(B, H_kv, n_tgrp, group_size, D).transpose(-1, -2).contiguous()  # [B, H, n_tgrp, D, 64]
        kt_hat, k_bytes = _q_deq_last_dim(kt)
        k_hat_prefix = kt_hat.transpose(-1, -2).contiguous().view(B, H_kv, L_grp, D)

    if rem > 0:
        k_hat = torch.cat([k_hat_prefix, k[:, :, L_grp:, :]], dim=2)
        v_hat = torch.cat([v_hat_prefix, v[:, :, L_grp:, :]], dim=2)
    else:
        k_hat, v_hat = k_hat_prefix, v_hat_prefix

    rem_bytes = B * H_kv * rem * 2 * D * 2
    return k_hat, v_hat, k_bytes + v_bytes + rem_bytes


def pack_and_unpack_kv_benchmark_tensors(
    k: torch.Tensor, v: torch.Tensor, bits: int, layout: str, group_size: int = KV_GROUP_SIZE
) -> Tuple[Tuple[torch.Tensor, ...], int]:
    """Actual physical packing of KV tensors into uint8 + FP16 scales/zero-points."""
    B, H_kv, L, D = k.shape
    L_grp = (L // group_size) * group_size

    def _pack_last(x: torch.Tensor):
        orig_shape = x.shape
        n_g = orig_shape[-1] // group_size
        xg = x.float().view(*orig_shape[:-1], n_g, group_size)
        q, scale, offset = _zp_quantize(xg, bits)
        packed = pack_uint_values(q, bits)
        return packed, scale, offset, orig_shape

    v_pack = _pack_last(v[:, :, :L_grp, :])
    if layout == "tokenwise":
        k_pack = _pack_last(k[:, :, :L_grp, :])
    else:
        n_tgrp = L_grp // group_size
        kt = k[:, :, :L_grp, :].view(B, H_kv, n_tgrp, group_size, D).transpose(-1, -2).contiguous()
        k_pack = _pack_last(kt)

    k_rem = k[:, :, L_grp:, :]
    v_rem = v[:, :, L_grp:, :]
    total_bytes = (
        k_pack[0].numel() + k_pack[1].numel() * 2 + k_pack[2].numel() * 2
        + v_pack[0].numel() + v_pack[1].numel() * 2 + v_pack[2].numel() * 2
        + k_rem.numel() * 2 + v_rem.numel() * 2
    )
    return (k_pack, v_pack, k_rem, v_rem, L_grp), int(total_bytes)


def unpack_kv_benchmark_tensors(
    pkg: Tuple[Any, ...], bits: int, layout: str, group_size: int = KV_GROUP_SIZE
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Physically unpack uint8 + FP16 scales/zero-points back to FP16 K, V."""
    k_pack, v_pack, k_rem, v_rem, L_grp = pkg

    def _unpack_last(pack_tuple):
        packed, scale, offset, orig_shape = pack_tuple
        n_g = orig_shape[-1] // group_size
        numel = int(np.prod(orig_shape))
        q = unpack_uint_values(packed, bits, numel).view(*orig_shape[:-1], n_g, group_size)
        return _zp_dequantize(q, scale, offset).view(*orig_shape)

    v_hat = _unpack_last(v_pack)
    k_raw = _unpack_last(k_pack)
    if layout == "kivi":
        B, H_kv, n_tgrp, D, _ = k_raw.shape
        k_hat = k_raw.transpose(-1, -2).contiguous().view(B, H_kv, L_grp, D)
    else:
        k_hat = k_raw

    if k_rem.shape[2] > 0:
        k_hat = torch.cat([k_hat, k_rem], dim=2)
        v_hat = torch.cat([v_hat, v_rem], dim=2)
    return k_hat, v_hat


def tokenize_kv_case(case: Dict[str, Any], tokenizer) -> Dict[str, Any]:
    """Tokenize KV prompt into pre-question prefix, question suffix, and evidence token indices."""
    user_text = case["user_text"]
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    marker = "\nQUESTION_BEGIN\n"
    m_pos = rendered.index(marker)
    pre_str = rendered[:m_pos]

    full_ids = tokenizer.encode(rendered, add_special_tokens=False)
    pre_ids_raw = tokenizer.encode(pre_str, add_special_tokens=False)
    # Longest common prefix guarantees exact alignment even across rare BPE boundaries
    l_pre = 0
    for a, b in zip(full_ids, pre_ids_raw):
        if a != b:
            break
        l_pre += 1
    pre_ids = full_ids[:l_pre]
    suffix_ids = full_ids[l_pre:]

    # Map evidence character offsets in user_text into token indices in pre_ids
    u_start = rendered.index(user_text)
    ev_char_s = u_start + int(case["evidence_char_start"])
    ev_char_e = u_start + int(case["evidence_char_end"])

    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ev_tok_indices = [
        t_idx
        for t_idx, (a, b) in enumerate(enc["offset_mapping"][:l_pre])
        if b > ev_char_s and a < ev_char_e
    ]
    assert len(ev_tok_indices) > 0, f"No evidence tokens found for {case['id']}"

    code_ids = tokenizer.encode(case["code"], add_special_tokens=False)
    return {
        "id": case["id"],
        "code": case["code"],
        "code_ids": code_ids,
        "target_tokens": int(case["target_tokens"]),
        "position": case["position"],
        "distractors": int(case["distractors"]),
        "full_ids": full_ids,
        "pre_ids": pre_ids,
        "suffix_ids": suffix_ids,
        "l_pre": l_pre,
        "l_suffix": len(suffix_ids),
        "l_full": len(full_ids),
        "evidence_token_indices": ev_tok_indices,
    }


@torch.inference_mode()
def compute_question_aware_importance(
    model: nn.Module,
    pre_cache: DynamicCache,
    suffix_ids: List[int],
    l_pre: int,
    device: torch.device,
) -> List[torch.Tensor]:
    """Compute SnapKV-inspired importance [H_kv, l_pre] per layer using working SDPA model.

    Hooks q_proj during the question-suffix forward pass, applies exact rotary embeddings at
    positions [l_pre .. l_pre + len(suffix_ids) - 1], and computes masked FP32 attention
    against existing rotary-positioned cached keys.
    """
    n_layers = len(model.model.layers)
    h_q = model.config.num_attention_heads
    h_kv = model.config.num_key_value_heads
    n_rep = h_q // h_kv
    d_h = model.config.hidden_size // h_q

    l_suf = len(suffix_ids)
    suf_tensor = torch.tensor(suffix_ids, dtype=torch.long, device=device).unsqueeze(0)
    pos_ids = torch.arange(l_pre, l_pre + l_suf, device=device, dtype=torch.long).unsqueeze(0)
    cache_pos = torch.arange(l_pre, l_pre + l_suf, device=device, dtype=torch.long)

    # Clone cache so scoring never mutates pre_cache
    tmp_kv = [(get_cache_kv(pre_cache, l)[0].clone(), get_cache_kv(pre_cache, l)[1].clone()) for l in range(n_layers)]
    tmp_cache = build_dynamic_cache(tmp_kv)

    q_captured: List[torch.Tensor] = [torch.empty(0) for _ in range(n_layers)]
    handles = []
    for l_idx, blk in enumerate(model.model.layers):
        def _make_hook(li: int):
            def _hook(_m, _inp, out):
                q_captured[li] = out.detach()
            return _hook
        handles.append(blk.self_attn.q_proj.register_forward_hook(_make_hook(l_idx)))

    _ = model(
        input_ids=suf_tensor,
        past_key_values=tmp_cache,
        position_ids=pos_ids,
        cache_position=cache_pos,
        use_cache=True,
    )
    for h in handles:
        h.remove()

    # Compute cos/sin for suffix positions
    dummy_x = torch.empty((1, l_suf, model.config.hidden_size), device=device, dtype=torch.float16)
    cos, sin = model.model.rotary_emb(dummy_x, pos_ids)

    importance_per_layer: List[torch.Tensor] = []
    scale = 1.0 / math.sqrt(d_h)
    for l_idx in range(n_layers):
        q_raw = q_captured[l_idx].view(1, l_suf, h_q, d_h).transpose(1, 2)
        # Apply rotary embedding to Q only (dummy K avoids redundant copy)
        q_rot, _ = apply_rotary_pos_emb(q_raw, q_raw, cos, sin)
        k_pre, _ = get_cache_kv(pre_cache, l_idx)
        k_rep = repeat_kv(k_pre, n_rep)  # [1, H_q, l_pre, d_h]

        scores = torch.matmul(q_rot.float(), k_rep.float().transpose(-1, -2)) * scale  # [1, H_q, l_suf, l_pre]
        probs = F.softmax(scores, dim=-1)
        # Pool over suffix query tokens and GQA query group -> [H_kv, l_pre]
        imp = probs.mean(dim=2).view(1, h_kv, n_rep, l_pre).mean(dim=2).squeeze(0)
        importance_per_layer.append(imp)

    del tmp_cache, tmp_kv
    return importance_per_layer


def select_positions_per_kv_head(
    importance_per_layer: Optional[List[torch.Tensor]],
    l_pre: int,
    k_keep: int,
    policy: str,
    h_kv: int,
    device: torch.device,
) -> List[torch.Tensor]:
    """Select sorted position indices [H_kv, k_keep] per layer preserving sink(8) & recent(64)."""
    n_layers = len(importance_per_layer) if importance_per_layer is not None else 28
    sinks = torch.arange(0, KV_SINK_TOKENS, device=device, dtype=torch.long)
    recents = torch.arange(l_pre - KV_RECENT_TOKENS, l_pre, device=device, dtype=torch.long)
    n_extra = k_keep - (KV_SINK_TOKENS + KV_RECENT_TOKENS)

    selected: List[torch.Tensor] = []
    if policy == "sink_recent":
        extra = torch.arange(l_pre - KV_RECENT_TOKENS - n_extra, l_pre - KV_RECENT_TOKENS, device=device, dtype=torch.long)
        pos = torch.cat([sinks, extra, recents], dim=0).unsqueeze(0).expand(h_kv, -1).contiguous()
        return [pos.clone() for _ in range(n_layers)]

    assert importance_per_layer is not None
    mid_lo = KV_SINK_TOKENS
    mid_hi = l_pre - KV_RECENT_TOKENS
    for imp in importance_per_layer:
        # imp: [H_kv, l_pre]
        if n_extra > 0:
            mid_scores = imp[:, mid_lo:mid_hi]
            _, top_rel = torch.topk(mid_scores, n_extra, dim=-1, largest=True)
            mid_pos = top_rel + mid_lo
            pos = torch.cat(
                [sinks.unsqueeze(0).expand(h_kv, -1), mid_pos, recents.unsqueeze(0).expand(h_kv, -1)],
                dim=-1,
            )
            pos, _ = torch.sort(pos, dim=-1)
        else:
            pos = torch.cat([sinks, recents], dim=0).unsqueeze(0).expand(h_kv, -1).contiguous()
        selected.append(pos)
    return selected


def _gather_kv_by_positions(
    k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather [1, H_kv, k_keep, D] from [1, H_kv, L, D] using pos [H_kv, k_keep]."""
    D = k.shape[-1]
    idx = pos.unsqueeze(0).unsqueeze(-1).expand(1, k.shape[1], pos.shape[1], D)
    return torch.gather(k, dim=2, index=idx), torch.gather(v, dim=2, index=idx)


@torch.inference_mode()
def evaluate_policy_on_case(
    model: nn.Module,
    tokenizer,
    tok_case: Dict[str, Any],
    policy: str,
    pre_cache_fp16: DynamicCache,
    fp16_first_logits: torch.Tensor,
    importance_per_layer: Optional[List[torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Run one cache policy on a single tokenized KV case with exact byte accounting & metrics."""
    n_layers = len(model.model.layers)
    h_kv = model.config.num_key_value_heads
    d_h = model.config.hidden_size // model.config.num_attention_heads
    l_pre = tok_case["l_pre"]
    l_suf = tok_case["l_suffix"]
    l_full = tok_case["l_full"]
    budget_bytes, fp16_pre_bytes = compute_kv_budget_bytes(l_pre, n_layers, h_kv, d_h, bits=4)

    torch.cuda.reset_peak_memory_stats(device)
    reset_quant_diag()
    t_score0 = time.perf_counter()

    edited_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []
    evidence_retained_frac: Optional[float] = None
    k_recon_rel_l2 = 0.0
    v_recon_rel_l2 = 0.0
    realized_pre_bytes = 0
    quant_mode: Optional[Tuple[int, str]] = None  # (bits, layout) for dynamic decode group packing

    if policy == "fp16_full":
        for l_idx in range(n_layers):
            k0, v0 = get_cache_kv(pre_cache_fp16, l_idx)
            edited_kv.append((k0.clone(), v0.clone()))
        realized_pre_bytes = fp16_pre_bytes
        evidence_retained_frac = 1.0

    elif policy in ("c2_sink_recent", "c2_question_aware"):
        k_keep, realized_pre_bytes = max_eviction_positions_for_budget(l_pre, budget_bytes, n_layers, h_kv, d_h)
        assert realized_pre_bytes <= budget_bytes
        mode = "sink_recent" if policy == "c2_sink_recent" else "question_aware"
        pos_list = select_positions_per_kv_head(
            importance_per_layer if mode == "question_aware" else None, l_pre, k_keep, mode, h_kv, device
        )
        ev_set = set(tok_case["evidence_token_indices"])
        fracs = []
        for l_idx in range(n_layers):
            k0, v0 = get_cache_kv(pre_cache_fp16, l_idx)
            pos = pos_list[l_idx]
            edited_kv.append(_gather_kv_by_positions(k0, v0, pos))
            for h_i in range(h_kv):
                kept = set(pos[h_i].tolist())
                fracs.append(len(ev_set & kept) / len(ev_set))
        evidence_retained_frac = float(np.mean(fracs))

    elif policy in ("c3_tokenwise_int4", "c3_kivi_int4"):
        layout = "tokenwise" if policy == "c3_tokenwise_int4" else "kivi"
        quant_mode = (4, layout)
        k_err_sum = k_ref_sum = v_err_sum = v_ref_sum = 0.0
        for l_idx in range(n_layers):
            k0, v0 = get_cache_kv(pre_cache_fp16, l_idx)
            kh, vh, b_used = quantize_kv_tensors(k0, v0, bits=4, layout=layout)
            edited_kv.append((kh, vh))
            realized_pre_bytes += b_used
            k_err_sum += float((kh.float() - k0.float()).pow(2).sum().item())
            k_ref_sum += float(k0.float().pow(2).sum().item())
            v_err_sum += float((vh.float() - v0.float()).pow(2).sum().item())
            v_ref_sum += float(v0.float().pow(2).sum().item())
        assert realized_pre_bytes == budget_bytes
        k_recon_rel_l2 = (k_err_sum / max(k_ref_sum, 1e-12)) ** 0.5
        v_recon_rel_l2 = (v_err_sum / max(v_ref_sum, 1e-12)) ** 0.5

    elif policy == "c4_hybrid_int2_fp16":
        k_fp16, realized_pre_bytes = max_hybrid_fp16_positions_for_budget(l_pre, budget_bytes, n_layers, h_kv, d_h)
        assert realized_pre_bytes <= budget_bytes
        pos_fp16_list = select_positions_per_kv_head(
            importance_per_layer, l_pre, k_fp16, "question_aware", h_kv, device
        )
        ev_set = set(tok_case["evidence_token_indices"])
        fracs = []
        k_err_sum = k_ref_sum = v_err_sum = v_ref_sum = 0.0
        all_idx = torch.arange(l_pre, device=device, dtype=torch.long)

        for l_idx in range(n_layers):
            k0, v0 = get_cache_kv(pre_cache_fp16, l_idx)
            pos_hi = pos_fp16_list[l_idx]  # [H_kv, k_fp16]
            # Complement positions per KV head go into KIVI INT2
            pos_lo_rows = []
            for h_i in range(h_kv):
                kept_mask = torch.zeros(l_pre, dtype=torch.bool, device=device)
                kept_mask[pos_hi[h_i]] = True
                pos_lo_rows.append(all_idx[~kept_mask])
                fracs.append(len(ev_set & set(pos_hi[h_i].tolist())) / len(ev_set))
            pos_lo = torch.stack(pos_lo_rows, dim=0)  # [H_kv, L - k_fp16]

            k_hi, v_hi = _gather_kv_by_positions(k0, v0, pos_hi)
            k_lo, v_lo = _gather_kv_by_positions(k0, v0, pos_lo)
            k_lo_hat, v_lo_hat, _ = quantize_kv_tensors(k_lo, v_lo, bits=2, layout="kivi")

            # Scatter back to original chronological positions so rotary order is preserved
            k_rec = torch.empty_like(k0)
            v_rec = torch.empty_like(v0)
            idx_hi = pos_hi.unsqueeze(0).unsqueeze(-1).expand(1, h_kv, pos_hi.shape[1], d_h)
            idx_lo = pos_lo.unsqueeze(0).unsqueeze(-1).expand(1, h_kv, pos_lo.shape[1], d_h)
            k_rec.scatter_(2, idx_hi, k_hi)
            k_rec.scatter_(2, idx_lo, k_lo_hat)
            v_rec.scatter_(2, idx_hi, v_hi)
            v_rec.scatter_(2, idx_lo, v_lo_hat)
            edited_kv.append((k_rec, v_rec))

            k_err_sum += float((k_rec.float() - k0.float()).pow(2).sum().item())
            k_ref_sum += float(k0.float().pow(2).sum().item())
            v_err_sum += float((v_rec.float() - v0.float()).pow(2).sum().item())
            v_ref_sum += float(v0.float().pow(2).sum().item())
        evidence_retained_frac = float(np.mean(fracs))
        k_recon_rel_l2 = (k_err_sum / max(k_ref_sum, 1e-12)) ** 0.5
        v_recon_rel_l2 = (v_err_sum / max(v_ref_sum, 1e-12)) ** 0.5
    else:
        raise ValueError(f"Unknown cache policy: {policy}")

    torch.cuda.synchronize(device)
    compress_time_s = time.perf_counter() - t_score0
    prompt_quant_diag = dict(QUANT_DIAG)   # prompt-cache quantization groups (before decode-time flushes)

    # Prefill the identical question suffix with original rotary position_ids & physical cache_position
    cache = build_dynamic_cache(edited_kv)
    phys_len = cache.get_seq_length()
    suf_tensor = torch.tensor(tok_case["suffix_ids"], dtype=torch.long, device=device).unsqueeze(0)
    pos_ids = torch.arange(l_pre, l_full, device=device, dtype=torch.long).unsqueeze(0)
    cache_pos = torch.arange(phys_len, phys_len + l_suf, device=device, dtype=torch.long)

    torch.cuda.synchronize(device)
    t_suf0 = time.perf_counter()
    suf_out = model(
        input_ids=suf_tensor,
        past_key_values=cache,
        position_ids=pos_ids,
        cache_position=cache_pos,
        use_cache=True,
    )
    torch.cuda.synchronize(device)
    suffix_prefill_s = time.perf_counter() - t_suf0

    trailing_start = (l_pre // KV_GROUP_SIZE) * KV_GROUP_SIZE

    def _flush_complete_groups(kv_cache: DynamicCache) -> None:
        nonlocal trailing_start
        if quant_mode is None:
            return
        q_bits, q_layout = quant_mode
        while kv_cache.get_seq_length() - trailing_start >= KV_GROUP_SIZE:
            g_end = trailing_start + KV_GROUP_SIZE
            for li in range(n_layers):
                kl, vl = get_cache_kv(kv_cache, li)
                kh, vh, _ = quantize_kv_tensors(
                    kl[:, :, trailing_start:g_end, :], vl[:, :, trailing_start:g_end, :], bits=q_bits, layout=q_layout
                )
                kl[:, :, trailing_start:g_end, :].copy_(kh)
                vl[:, :, trailing_start:g_end, :].copy_(vh)
            trailing_start = g_end

    _flush_complete_groups(suf_out.past_key_values)

    # Post-prefill logit KL(FP16 || compressed)
    p_ref = F.softmax(fp16_first_logits.float(), dim=-1).clamp(min=1e-12)
    log_p_ref = torch.log(p_ref)
    log_p_cmp = F.log_softmax(suf_out.logits[0, -1, :].float(), dim=-1)
    logit_kl = float(torch.sum(p_ref * (log_p_ref - log_p_cmp)).item())

    # Reference-answer teacher-forced NLL (using a lightweight copy of cache tail)
    code_ids = tok_case["code_ids"]
    nll_cache = build_dynamic_cache(
        [(get_cache_kv(suf_out.past_key_values, l)[0].clone(), get_cache_kv(suf_out.past_key_values, l)[1].clone()) for l in range(n_layers)]
    )
    ans_nll = 0.0
    prev_logits = suf_out.logits[0, -1, :].float()
    for t_i, tok_id in enumerate(code_ids):
        lp = F.log_softmax(prev_logits, dim=-1)[tok_id]
        ans_nll -= float(lp.item())
        if t_i + 1 < len(code_ids):
            step_in = torch.tensor([[tok_id]], dtype=torch.long, device=device)
            cur_p = nll_cache.get_seq_length()
            out_step = model(
                input_ids=step_in,
                past_key_values=nll_cache,
                position_ids=torch.tensor([[l_full + t_i]], device=device, dtype=torch.long),
                cache_position=torch.tensor([cur_p], device=device, dtype=torch.long),
                use_cache=True,
            )
            prev_logits = out_step.logits[0, -1, :].float()
    del nll_cache
    ans_mean_nll = ans_nll / max(len(code_ids), 1)

    # Free-running greedy generation (applying consistent quantization to newly generated complete groups)
    gen_cache = suf_out.past_key_values
    next_tok = torch.argmax(suf_out.logits[:, -1:, :], dim=-1)
    gen_ids: List[int] = [int(next_tok.item())]
    eos_id = tokenizer.eos_token_id

    torch.cuda.synchronize(device)
    t_dec0 = time.perf_counter()
    for step_idx in range(1, KV_MAX_NEW_TOKENS):
        if gen_ids[-1] == eos_id:
            break
        cur_p = gen_cache.get_seq_length()
        step_in = torch.tensor([[gen_ids[-1]]], dtype=torch.long, device=device)
        step_out = model(
            input_ids=step_in,
            past_key_values=gen_cache,
            position_ids=torch.tensor([[l_full + step_idx - 1]], device=device, dtype=torch.long),
            cache_position=torch.tensor([cur_p], device=device, dtype=torch.long),
            use_cache=True,
        )
        gen_cache = step_out.past_key_values
        _flush_complete_groups(gen_cache)

        nxt = int(torch.argmax(step_out.logits[:, -1, :], dim=-1).item())
        gen_ids.append(nxt)
    torch.cuda.synchronize(device)
    decode_time_s = time.perf_counter() - t_dec0
    peak_alloc_bytes = int(torch.cuda.max_memory_allocated(device))

    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    pred_code = extract_five_digit_code(gen_text)
    exact_match = int(pred_code == tok_case["code"])

    shared_decode_bytes = 4 * n_layers * h_kv * d_h * (l_suf + len(gen_ids))
    del gen_cache, edited_kv

    return {
        "id": tok_case["id"],
        "target_tokens": tok_case["target_tokens"],
        "position": tok_case["position"],
        "distractors": tok_case["distractors"],
        "l_pre": l_pre,
        "l_suffix": l_suf,
        "l_full": l_full,
        "gen_tokens": len(gen_ids),
        "gold_code": tok_case["code"],
        "pred_code": pred_code,
        "generated_text": gen_text,
        "exact_match": exact_match,
        "ref_answer_nll": ans_mean_nll,
        "post_prefill_logit_kl": logit_kl,
        "evidence_retained_frac": evidence_retained_frac,
        "k_recon_rel_l2": k_recon_rel_l2,
        "v_recon_rel_l2": v_recon_rel_l2,
        "budget_int4_bytes": budget_bytes,
        "fp16_pre_bytes": fp16_pre_bytes,
        "realized_pre_bytes": realized_pre_bytes,
        "realized_frac_of_fp16": realized_pre_bytes / fp16_pre_bytes,
        "shared_decode_fp16_bytes": shared_decode_bytes,
        "total_live_cache_bytes": realized_pre_bytes + shared_decode_bytes,
        "quant_groups": prompt_quant_diag["groups"],
        "quant_groups_scale_floor_active": prompt_quant_diag["scale_floor_active"],
        "compress_time_s": compress_time_s,
        "suffix_prefill_s": suffix_prefill_s,
        "decode_time_s": decode_time_s,
        "peak_allocated_bytes": peak_alloc_bytes,
    }


@torch.inference_mode()
def run_c5_packed_microbenchmarks(
    n_layers: int, h_kv: int, d_h: int, h_q: int, device: str = "cuda:0"
) -> List[Dict[str, Any]]:
    """Independently benchmark packed KV encode/decode & decode-step latency at B in {1,8}, L in {2048,4096}."""
    dev = torch.device(device)
    rows: List[Dict[str, Any]] = []
    scale = 1.0 / math.sqrt(d_h)

    for B in KV_MICROBENCH_BATCHES:
        for L in KV_MICROBENCH_LENGTHS:
            torch.manual_seed(SEED + B * 10000 + L)
            # Benchmark single-layer KV cache shapes (reported both per-layer and x28 scaled note)
            k = torch.randn((B, h_kv, L, d_h), device=dev, dtype=torch.float16)
            v = torch.randn((B, h_kv, L, d_h), device=dev, dtype=torch.float16)
            q_step = torch.randn((B, h_q, 1, d_h), device=dev, dtype=torch.float16)

            def _bench(fn) -> Tuple[float, float]:
                for _ in range(KV_MICROBENCH_WARMUP):
                    fn()
                torch.cuda.synchronize(dev)
                ts = []
                for _ in range(KV_MICROBENCH_REPS):
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    fn()
                    torch.cuda.synchronize(dev)
                    t1 = time.perf_counter()
                    ts.append((t1 - t0) * 1000.0)
                return float(np.mean(ts)), float(np.std(ts, ddof=1))

            # FP16 reference decode step
            def _fp16_step():
                kr = repeat_kv(k, h_q // h_kv)
                vr = repeat_kv(v, h_q // h_kv)
                _ = F.scaled_dot_product_attention(q_step, kr, vr, scale=scale)

            fp16_step_ms, fp16_step_std = _bench(_fp16_step)
            rows.append(
                {
                    "B": B,
                    "L": L,
                    "config": "fp16_reference",
                    "serialized_bytes_per_layer": B * h_kv * L * d_h * 4,
                    "serialized_bytes_28_layers": n_layers * B * h_kv * L * d_h * 4,
                    "pack_ms": 0.0,
                    "unpack_ms": 0.0,
                    "decode_step_with_unpack_ms": fp16_step_ms,
                    "decode_step_std_ms": fp16_step_std,
                }
            )

            for name, bits, layout in (
                ("tokenwise_int4", 4, "tokenwise"),
                ("kivi_int4", 4, "kivi"),
                ("kivi_int2", 2, "kivi"),
            ):
                pkg, ser_bytes = pack_and_unpack_kv_benchmark_tensors(k, v, bits=bits, layout=layout)

                def _pack():
                    _ = pack_and_unpack_kv_benchmark_tensors(k, v, bits=bits, layout=layout)

                def _unpack():
                    _ = unpack_kv_benchmark_tensors(pkg, bits=bits, layout=layout)

                def _decode_with_unpack():
                    k_u, v_u = unpack_kv_benchmark_tensors(pkg, bits=bits, layout=layout)
                    kr = repeat_kv(k_u, h_q // h_kv)
                    vr = repeat_kv(v_u, h_q // h_kv)
                    _ = F.scaled_dot_product_attention(q_step, kr, vr, scale=scale)

                pack_ms, _ = _bench(_pack)
                unpack_ms, _ = _bench(_unpack)
                step_ms, step_std = _bench(_decode_with_unpack)
                rows.append(
                    {
                        "B": B,
                        "L": L,
                        "config": name,
                        "serialized_bytes_per_layer": ser_bytes,
                        "serialized_bytes_28_layers": n_layers * ser_bytes,
                        "pack_ms": pack_ms,
                        "unpack_ms": unpack_ms,
                        "decode_step_with_unpack_ms": step_ms,
                        "decode_step_std_ms": step_std,
                        "speedup_vs_fp16_step": fp16_step_ms / step_ms,
                    }
                )
            del k, v, q_step
            torch.cuda.empty_cache()
    return rows


def _paired_bootstrap_acc_diff(
    recs_a: List[Dict[str, Any]],
    recs_b: List[Dict[str, Any]],
    n_resamples: int = KV_BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
) -> Dict[str, Any]:
    a = np.array([r["exact_match"] for r in recs_a], dtype=np.float64)
    b = np.array([r["exact_match"] for r in recs_b], dtype=np.float64)
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    diff = (a[idx] - b[idx]).mean(axis=1)
    return {
        "n_prompts": n,
        "n_resamples": n_resamples,
        "acc_a": float(a.mean()),
        "acc_b": float(b.mean()),
        "diff_point": float(a.mean() - b.mean()),
        "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
    }


def run_part_c(data_root: Path, revisions_obj: Dict[str, Any], device: str = "cuda:0", limit: Optional[int] = None) -> Dict[str, Any]:
    """Execute full Part C (C1-C5) KV-cache experiments on Qwen/Qwen2.5-1.5B-Instruct."""
    dev = torch.device(device)
    rev = revisions_obj["revisions"].get("model_target")
    kwargs = {"revision": rev} if rev else {}
    tok = AutoTokenizer.from_pretrained(PART_C_MODEL_ID, use_fast=True, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        PART_C_MODEL_ID, torch_dtype=torch.float16, attn_implementation="sdpa", **kwargs
    ).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = len(model.model.layers)
    h_kv = model.config.num_key_value_heads
    h_q = model.config.num_attention_heads
    d_h = model.config.hidden_size // h_q

    raw_cases = load_kv_cases(data_root, limit=limit)
    tok_cases = [tokenize_kv_case(c, tok) for c in raw_cases]

    # C1 Validation: check split-prefill equivalence & finite logits on first 5 cases
    c1_checks = []
    for tc in tok_cases[:5]:
        full_t = torch.tensor(tc["full_ids"], dtype=torch.long, device=dev).unsqueeze(0)
        with torch.inference_mode():
            direct_out = model(input_ids=full_t, use_cache=False).logits[0, -1, :].float()
            pre_t = torch.tensor(tc["pre_ids"], dtype=torch.long, device=dev).unsqueeze(0)
            pre_out = model(input_ids=pre_t, use_cache=True)
            suf_t = torch.tensor(tc["suffix_ids"], dtype=torch.long, device=dev).unsqueeze(0)
            pos_ids = torch.arange(tc["l_pre"], tc["l_full"], device=dev, dtype=torch.long).unsqueeze(0)
            cache_pos = torch.arange(tc["l_pre"], tc["l_full"], device=dev, dtype=torch.long)
            split_out = model(
                input_ids=suf_t,
                past_key_values=pre_out.past_key_values,
                position_ids=pos_ids,
                cache_position=cache_pos,
                use_cache=True,
            ).logits[0, -1, :].float()
        c1_checks.append(
            {
                "id": tc["id"],
                "logits_finite": bool(torch.isfinite(direct_out).all().item() and torch.isfinite(split_out).all().item()),
                "max_abs_logit_diff": float((direct_out - split_out).abs().max().item()),
            }
        )

    policies = (
        "fp16_full",
        "c2_sink_recent",
        "c2_question_aware",
        "c3_tokenwise_int4",
        "c3_kivi_int4",
        "c4_hybrid_int2_fp16",
    )
    per_policy_records: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policies}

    for idx, tc in enumerate(tok_cases):
        pre_t = torch.tensor(tc["pre_ids"], dtype=torch.long, device=dev).unsqueeze(0)
        torch.cuda.synchronize(dev)
        t_pre0 = time.perf_counter()
        with torch.inference_mode():
            pre_out = model(input_ids=pre_t, use_cache=True)
        torch.cuda.synchronize(dev)
        pre_time_s = time.perf_counter() - t_pre0

        pre_cache = pre_out.past_key_values
        # Reference FP16 post-prefill logits for KL
        with torch.inference_mode():
            tmp_kv = [(get_cache_kv(pre_cache, l)[0].clone(), get_cache_kv(pre_cache, l)[1].clone()) for l in range(n_layers)]
            tmp_c = build_dynamic_cache(tmp_kv)
            suf_t = torch.tensor(tc["suffix_ids"], dtype=torch.long, device=dev).unsqueeze(0)
            pos_ids = torch.arange(tc["l_pre"], tc["l_full"], device=dev, dtype=torch.long).unsqueeze(0)
            cache_pos = torch.arange(tc["l_pre"], tc["l_full"], device=dev, dtype=torch.long)
            fp16_logits = model(
                input_ids=suf_t, past_key_values=tmp_c, position_ids=pos_ids, cache_position=cache_pos, use_cache=True
            ).logits[0, -1, :].detach()
            del tmp_c, tmp_kv

        # Compute question-aware importance once per prompt (shared by C2 question_aware and C4 hybrid)
        t_imp0 = time.perf_counter()
        importance = compute_question_aware_importance(model, pre_cache, tc["suffix_ids"], tc["l_pre"], dev)
        torch.cuda.synchronize(dev)
        imp_time_s = time.perf_counter() - t_imp0

        for pol in policies:
            rec = evaluate_policy_on_case(
                model,
                tok,
                tc,
                pol,
                pre_cache,
                fp16_logits,
                importance_per_layer=importance if pol in ("c2_question_aware", "c4_hybrid_int2_fp16") else None,
                device=dev,
            )
            rec["pre_question_prefill_s"] = pre_time_s
            rec["importance_scoring_s"] = imp_time_s if pol in ("c2_question_aware", "c4_hybrid_int2_fp16") else 0.0
            per_policy_records[pol].append(rec)

        del pre_cache, importance, fp16_logits
        if (idx + 1) % 20 == 0 or (idx + 1) == len(tok_cases):
            print(f"[Part C] Processed {idx + 1}/{len(tok_cases)} KV cases", flush=True)

    # Compute conditional accuracy given FP16 baseline correctness & summaries
    ref_correct_flags = [r["exact_match"] == 1 for r in per_policy_records["fp16_full"]]
    policy_summaries: Dict[str, Any] = {}
    for pol in policies:
        recs = per_policy_records[pol]
        cond_recs = [r for r, ok in zip(recs, ref_correct_flags) if ok]
        ev_vals = [r["evidence_retained_frac"] for r in recs if r["evidence_retained_frac"] is not None]
        policy_summaries[pol] = {
            "n_prompts": len(recs),
            "unconditional_accuracy": float(np.mean([r["exact_match"] for r in recs])),
            "conditional_accuracy_on_fp16_correct": float(np.mean([r["exact_match"] for r in cond_recs])) if cond_recs else None,
            "n_fp16_correct": len(cond_recs),
            "mean_ref_answer_nll": float(np.mean([r["ref_answer_nll"] for r in recs])),
            "mean_post_prefill_kl": float(np.mean([r["post_prefill_logit_kl"] for r in recs])),
            "mean_evidence_retained_frac": float(np.mean(ev_vals)) if ev_vals else None,
            "mean_k_recon_rel_l2": float(np.mean([r["k_recon_rel_l2"] for r in recs])),
            "mean_v_recon_rel_l2": float(np.mean([r["v_recon_rel_l2"] for r in recs])),
            "mean_realized_pre_bytes": float(np.mean([r["realized_pre_bytes"] for r in recs])),
            "mean_realized_frac_of_fp16": float(np.mean([r["realized_frac_of_fp16"] for r in recs])),
            "mean_total_live_cache_bytes": float(np.mean([r["total_live_cache_bytes"] for r in recs])),
            "mean_prefill_s": float(np.mean([r["pre_question_prefill_s"] + r["suffix_prefill_s"] for r in recs])),
            "mean_compress_and_score_s": float(np.mean([r["compress_time_s"] + r["importance_scoring_s"] for r in recs])),
            "mean_decode_s": float(np.mean([r["decode_time_s"] for r in recs])),
            "max_peak_allocated_bytes": int(max(r["peak_allocated_bytes"] for r in recs)),
            "quant_groups_total": int(sum(r["quant_groups"] for r in recs)),
            "quant_groups_scale_floor_active": int(sum(r["quant_groups_scale_floor_active"] for r in recs)),
        }

    bootstrap_diffs = {
        "c2_question_aware_vs_c2_sink_recent": _paired_bootstrap_acc_diff(
            per_policy_records["c2_question_aware"], per_policy_records["c2_sink_recent"]
        ),
        "c3_kivi_int4_vs_c3_tokenwise_int4": _paired_bootstrap_acc_diff(
            per_policy_records["c3_kivi_int4"], per_policy_records["c3_tokenwise_int4"]
        ),
        "c4_hybrid_vs_c2_question_aware": _paired_bootstrap_acc_diff(
            per_policy_records["c4_hybrid_int2_fp16"], per_policy_records["c2_question_aware"]
        ),
        "c4_hybrid_vs_c3_kivi_int4": _paired_bootstrap_acc_diff(
            per_policy_records["c4_hybrid_int2_fp16"], per_policy_records["c3_kivi_int4"]
        ),
        "c4_hybrid_vs_fp16_full": _paired_bootstrap_acc_diff(
            per_policy_records["c4_hybrid_int2_fp16"], per_policy_records["fp16_full"]
        ),
    }

    # Save a fixed set of 4 aligned qualitative cases with evidence spans and FP16 selection masks
    qual_indices = [i for i in (0, 10, 30, 90) if i < len(tok_cases)]
    aligned_qualitative: List[Dict[str, Any]] = []
    sample_layers = sorted({0, n_layers // 2, n_layers - 1})
    for qi in qual_indices:
        tc = tok_cases[qi]
        rc = raw_cases[qi]
        pre_t = torch.tensor(tc["pre_ids"], dtype=torch.long, device=dev).unsqueeze(0)
        with torch.inference_mode():
            pre_out = model(input_ids=pre_t, use_cache=True)
        imp = compute_question_aware_importance(model, pre_out.past_key_values, tc["suffix_ids"], tc["l_pre"], dev)
        budget_b, _ = compute_kv_budget_bytes(tc["l_pre"], n_layers, h_kv, d_h, bits=4)
        k_ev, _ = max_eviction_positions_for_budget(tc["l_pre"], budget_b, n_layers, h_kv, d_h)
        k_hyb, _ = max_hybrid_fp16_positions_for_budget(tc["l_pre"], budget_b, n_layers, h_kv, d_h)
        pos_sr = select_positions_per_kv_head(None, tc["l_pre"], k_ev, "sink_recent", h_kv, dev)
        pos_qa = select_positions_per_kv_head(imp, tc["l_pre"], k_ev, "question_aware", h_kv, dev)
        pos_hyb = select_positions_per_kv_head(imp, tc["l_pre"], k_hyb, "question_aware", h_kv, dev)
        aligned_qualitative.append(
            {
                "id": tc["id"],
                "l_pre": tc["l_pre"],
                "evidence_text": rc["evidence_text"],
                "evidence_token_indices": tc["evidence_token_indices"],
                "generations": {pol: per_policy_records[pol][qi] for pol in policies},
                "fp16_selections_by_sample_layer": {
                    str(li): {
                        "c2_sink_recent": pos_sr[li].cpu().tolist(),
                        "c2_question_aware": pos_qa[li].cpu().tolist(),
                        "c4_hybrid_fp16": pos_hyb[li].cpu().tolist(),
                    }
                    for li in sample_layers
                },
            }
        )
        del pre_out, imp

    del model
    torch.cuda.empty_cache()

    print("[Part C] Running C5 packed encode/decode microbenchmarks...", flush=True)
    microbench = run_c5_packed_microbenchmarks(n_layers, h_kv, d_h, h_q, device=device)

    return {
        "model_id": PART_C_MODEL_ID,
        "model_revision": rev,
        "retention_granularity": "independent_per_layer_and_kv_head_with_uint16_position_indices",
        "c1_split_equivalence_checks": c1_checks,
        "policy_summaries": policy_summaries,
        "bootstrap_accuracy_diffs": bootstrap_diffs,
        "aligned_qualitative_cases": aligned_qualitative,
        "per_policy_records": per_policy_records,
        "c5_packed_microbenchmarks": microbench,
    }
