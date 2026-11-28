"""Quantization algorithms (Q1 Uniform, Q2 AWQ + folding, Q3 Mixed-Precision MILP) & bit packing."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .calibration import CalibrationArtifacts
from .config import QUANT_BITS_MIXED, QUANT_GROUP_SIZE
from .evaluation import evaluate_dev_perplexity
from .model_utils import attach_input_scale_hook, enumerate_eligible_projections, restore_layers_state


def pack_uint_values(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Physically pack integer values in [0, 2^bits - 1] into a 1D uint8 byte tensor."""
    flat = q.reshape(-1).to(torch.int32)
    n = flat.numel()
    if bits == 8:
        return flat.to(torch.uint8)
    if bits == 4:
        pad = n % 2
        if pad:
            flat = F.pad(flat, (0, pad))
        pairs = flat.view(-1, 2)
        return (pairs[:, 0] | (pairs[:, 1] << 4)).to(torch.uint8)
    if bits == 2:
        pad = (4 - (n % 4)) % 4
        if pad:
            flat = F.pad(flat, (0, pad))
        quads = flat.view(-1, 4)
        return (
            quads[:, 0] | (quads[:, 1] << 2) | (quads[:, 2] << 4) | (quads[:, 3] << 6)
        ).to(torch.uint8)
    if bits == 3:
        pad = (8 - (n % 8)) % 8
        if pad:
            flat = F.pad(flat, (0, pad))
        octs = flat.view(-1, 8)
        packed24 = (
            octs[:, 0]
            | (octs[:, 1] << 3)
            | (octs[:, 2] << 6)
            | (octs[:, 3] << 9)
            | (octs[:, 4] << 12)
            | (octs[:, 5] << 15)
            | (octs[:, 6] << 18)
            | (octs[:, 7] << 21)
        )
        b0 = packed24 & 0xFF
        b1 = (packed24 >> 8) & 0xFF
        b2 = (packed24 >> 16) & 0xFF
        return torch.stack([b0, b1, b2], dim=-1).reshape(-1).to(torch.uint8)
    raise ValueError(f"Unsupported bit width for packing: {bits}")


def unpack_uint_values(packed: torch.Tensor, bits: int, numel: int) -> torch.Tensor:
    """Unpack a 1D uint8 byte tensor back into `numel` integer values in [0, 2^bits - 1]."""
    p = packed.to(torch.int32)
    if bits == 8:
        return p[:numel]
    if bits == 4:
        v0 = p & 0x0F
        v1 = (p >> 4) & 0x0F
        return torch.stack([v0, v1], dim=-1).reshape(-1)[:numel]
    if bits == 2:
        v0 = p & 0x03
        v1 = (p >> 2) & 0x03
        v2 = (p >> 4) & 0x03
        v3 = (p >> 6) & 0x03
        return torch.stack([v0, v1, v2, v3], dim=-1).reshape(-1)[:numel]
    if bits == 3:
        triples = p.view(-1, 3)
        packed24 = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        cols = [((packed24 >> (3 * k)) & 0x07) for k in range(8)]
        return torch.stack(cols, dim=-1).reshape(-1)[:numel]
    raise ValueError(f"Unsupported bit width for unpacking: {bits}")


def quantize_matrix_groupwise(
    weight: torch.Tensor,
    bits: int,
    group_size: int = QUANT_GROUP_SIZE,
    verify_packing: bool = True,
) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Group-wise asymmetric PTQ along input columns with FP16 scale & FP16 zero-point."""
    out_f, in_f = weight.shape
    pad_cols = (group_size - (in_f % group_size)) % group_size
    w_f32 = weight.float()
    if pad_cols > 0:
        w_f32 = F.pad(w_f32, (0, pad_cols))
    padded_in = w_f32.shape[1]
    n_groups = padded_in // group_size
    wg = w_f32.view(out_f, n_groups, group_size)

    qmax = (1 << bits) - 1
    w_min = wg.amin(dim=-1, keepdim=True)
    w_max = wg.amax(dim=-1, keepdim=True)
    scale_fp16 = ((w_max - w_min) / qmax).clamp(min=1e-8).to(torch.float16)
    scale_f32 = scale_fp16.float()

    zp_fp16 = torch.clamp(torch.round(-w_min / scale_f32), 0.0, float(qmax)).to(torch.float16)
    zp_f32 = zp_fp16.float()

    q = torch.clamp(torch.round(wg / scale_f32) + zp_f32, 0.0, float(qmax)).to(torch.int32)
    w_hat = (scale_f32 * (q.float() - zp_f32)).to(torch.float16).view(out_f, padded_in)
    if pad_cols > 0:
        w_hat = w_hat[:, :in_f]

    # Physical bit packing & round-trip verification
    packed = pack_uint_values(q, bits)
    if verify_packing:
        unpacked = unpack_uint_values(packed, bits, q.numel()).view_as(q)
        if not torch.equal(unpacked, q):
            raise RuntimeError(f"Bit-packing round-trip failed for bits={bits}")

    total_groups = out_f * n_groups
    packed_q_bytes = int(packed.numel())
    scale_bytes = total_groups * 2
    zp_bytes = total_groups * 2
    byte_info = {
        "bits": bits,
        "group_size": group_size,
        "pad_cols": pad_cols,
        "num_groups": total_groups,
        "packed_q_bytes": packed_q_bytes,
        "scale_bytes": scale_bytes,
        "zp_bytes": zp_bytes,
        "total_matrix_bytes": packed_q_bytes + scale_bytes + zp_bytes,
    }
    return w_hat, byte_info


def compute_projection_packed_bytes(
    out_features: int,
    in_features: int,
    bits: int,
    extra_fp16_channel_scale: bool = False,
    group_size: int = QUANT_GROUP_SIZE,
) -> int:
    """Exact packed byte size for one projection under Q1/Q2/Q3 conventions."""
    pad_cols = (group_size - (in_features % group_size)) % group_size
    padded_in = in_features + pad_cols
    total_groups = out_features * (padded_in // group_size)
    total_q_vals = out_features * padded_in
    packed_q_bytes = (total_q_vals * bits + 7) // 8
    meta_bytes = total_groups * 4  # 2B FP16 scale + 2B FP16 zero-point
    extra_bytes = (in_features * 2) if extra_fp16_channel_scale else 0
    return packed_q_bytes + meta_bytes + extra_bytes


def apply_uniform_quantization(
    model: nn.Module,
    bits: int,
    param_stats: Dict[str, int],
    group_size: int = QUANT_GROUP_SIZE,
) -> Dict[str, Any]:
    """Apply Q1 uniform group-wise asymmetric PTQ to all eligible projections."""
    eligible = enumerate_eligible_projections(model)
    per_proj: Dict[str, Dict[str, Any]] = {}
    packed_q_bytes = 0
    scale_bytes = 0
    zp_bytes = 0

    with torch.no_grad():
        for info, mod in eligible:
            w_hat, binfo = quantize_matrix_groupwise(mod.weight.data, bits=bits, group_size=group_size)
            mod.weight.data.copy_(w_hat)
            packed_q_bytes += binfo["packed_q_bytes"]
            scale_bytes += binfo["scale_bytes"]
            zp_bytes += binfo["zp_bytes"]
            per_proj[info.key] = binfo

    excluded_bytes = int(param_stats["fp16_excluded_bytes"])
    eligible_packed_bytes = packed_q_bytes + scale_bytes + zp_bytes
    total_packed_bytes = eligible_packed_bytes + excluded_bytes
    return {
        "method": f"q1_uniform_int{bits}",
        "bits": bits,
        "group_size": group_size,
        "zero_point_dtype": "float16",
        "scale_dtype": "float16",
        "eligible_packed_q_bytes": packed_q_bytes,
        "eligible_scale_bytes": scale_bytes,
        "eligible_zp_bytes": zp_bytes,
        "extra_channel_scale_bytes": 0,
        "eligible_total_bytes": eligible_packed_bytes,
        "excluded_fp16_bytes": excluded_bytes,
        "total_packed_bytes": total_packed_bytes,
        "nominal_bits_per_eligible_weight": float(bits),
        "effective_bits_per_eligible_weight": (eligible_packed_bytes * 8.0) / param_stats["eligible_params"],
        "compression_ratio_vs_dense": param_stats["fp16_unique_bytes"] / total_packed_bytes,
        "per_projection": per_proj,
    }


@torch.inference_mode()
def apply_awq_quantization(
    model: nn.Module,
    bit_assignment: Dict[str, int],
    awq_scales_by_bit: Dict[int, Dict[str, torch.Tensor]],
    param_stats: Dict[str, int],
    verify_sequences: Optional[List[List[int]]] = None,
    ref_scale_bit: Optional[int] = None,
    device: str = "cuda:0",
    group_size: int = QUANT_GROUP_SIZE,
) -> Dict[str, Any]:
    """Apply AWQ per-channel scaling + algebraic folding + group-wise PTQ.

    Folding rules per Transformer block:
    - q_proj, k_proj, v_proj: shared scale folded into input_layernorm.weight (0 extra bytes).
    - down_proj: scale folded into up_proj.weight rows before up_proj quantization (0 extra bytes).
    - gate_proj, up_proj: shared scale folded into post_attention_layernorm.weight (0 extra bytes).
    - o_proj: compensating FP16 channel scale serialized & applied via input hook (3,072 B/layer).
    """
    dev = torch.device(device)
    eligible = enumerate_eligible_projections(model)
    proj_lookup = {info.key: (info, mod) for info, mod in eligible}

    # Capture pre-rescaling logits to verify algebraic invariance before rounding
    pre_logits = None
    if verify_sequences is not None:
        v_ids = torch.tensor(verify_sequences[:4], dtype=torch.long, device=dev)
        pre_logits = model(input_ids=v_ids, use_cache=False).logits.float()

    # Step 1: Apply full-precision AWQ scaling and inverse folding
    extra_channel_scale_bytes = 0
    folded_map: Dict[str, str] = {}
    with torch.no_grad():
        for l_idx, block in enumerate(model.model.layers):
            # Shared QKV scale folded into input_layernorm
            b_qkv = ref_scale_bit if ref_scale_bit is not None else bit_assignment[f"L{l_idx:02d}.q_proj"]
            s_qkv = awq_scales_by_bit[b_qkv][f"L{l_idx:02d}.q_proj"].to(device=dev, dtype=torch.float32)
            block.input_layernorm.weight.data.copy_(
                (block.input_layernorm.weight.data.float() / s_qkv).to(torch.float16)
            )
            for pname in ("q_proj", "k_proj", "v_proj"):
                key = f"L{l_idx:02d}.{pname}"
                mod = proj_lookup[key][1]
                mod.weight.data.copy_((mod.weight.data.float() * s_qkv.unsqueeze(0)).to(torch.float16))
                folded_map[key] = "folded_into_input_layernorm"

            # down_proj scale folded into up_proj output rows (up_proj has no bias in Qwen2.5)
            key_d = f"L{l_idx:02d}.down_proj"
            b_d = bit_assignment[key_d]
            s_d = awq_scales_by_bit[b_d][key_d].to(device=dev, dtype=torch.float32)
            assert block.mlp.up_proj.bias is None, "Expected up_proj.bias to be None for algebraic folding"
            block.mlp.up_proj.weight.data.copy_(
                (block.mlp.up_proj.weight.data.float() / s_d.view(-1, 1)).to(torch.float16)
            )
            block.mlp.down_proj.weight.data.copy_(
                (block.mlp.down_proj.weight.data.float() * s_d.unsqueeze(0)).to(torch.float16)
            )
            folded_map[key_d] = "folded_into_up_proj"

            # Shared gate/up scale folded into post_attention_layernorm
            b_gu = ref_scale_bit if ref_scale_bit is not None else bit_assignment[f"L{l_idx:02d}.gate_proj"]
            s_gu = awq_scales_by_bit[b_gu][f"L{l_idx:02d}.gate_proj"].to(device=dev, dtype=torch.float32)
            block.post_attention_layernorm.weight.data.copy_(
                (block.post_attention_layernorm.weight.data.float() / s_gu).to(torch.float16)
            )
            for pname in ("gate_proj", "up_proj"):
                key = f"L{l_idx:02d}.{pname}"
                mod = proj_lookup[key][1]
                mod.weight.data.copy_((mod.weight.data.float() * s_gu.unsqueeze(0)).to(torch.float16))
                folded_map[key] = "folded_into_post_attention_layernorm"

            # o_proj compensating FP16 channel scale serialized explicitly
            key_o = f"L{l_idx:02d}.o_proj"
            b_o = bit_assignment[key_o]
            s_o = awq_scales_by_bit[b_o][key_o].to(device=dev, dtype=torch.float32)
            inv_s_o = (1.0 / s_o).to(torch.float16)
            block.self_attn.o_proj.weight.data.copy_(
                (block.self_attn.o_proj.weight.data.float() * s_o.unsqueeze(0)).to(torch.float16)
            )
            attach_input_scale_hook(block.self_attn.o_proj, inv_s_o)
            extra_channel_scale_bytes += block.self_attn.o_proj.in_features * 2
            folded_map[key_o] = "serialized_fp16_channel_scale"

    # Step 2: Verify full-precision rescaling preserves outputs BEFORE rounding
    pre_rounding_check = None
    if pre_logits is not None:
        v_ids = torch.tensor(verify_sequences[:4], dtype=torch.long, device=dev)
        rescaled_logits = model(input_ids=v_ids, use_cache=False).logits.float()
        diff = (rescaled_logits - pre_logits).abs()
        pre_rounding_check = {
            "max_abs_logit_diff": float(diff.max().item()),
            "mean_abs_logit_diff": float(diff.mean().item()),
            "rel_l2_logit_diff": float(torch.norm(diff).item() / max(torch.norm(pre_logits).item(), 1e-12)),
        }

    # Step 3: Quantize each projection using the identical Q1 quantizer
    per_proj: Dict[str, Dict[str, Any]] = {}
    packed_q_bytes = 0
    scale_bytes = 0
    zp_bytes = 0
    weighted_bits_sum = 0

    with torch.no_grad():
        for info, mod in eligible:
            b = bit_assignment[info.key]
            w_hat, binfo = quantize_matrix_groupwise(mod.weight.data, bits=b, group_size=group_size)
            mod.weight.data.copy_(w_hat)
            ch_bytes = (info.in_features * 2) if info.proj_name == "o_proj" else 0
            binfo["extra_channel_scale_bytes"] = ch_bytes
            binfo["total_matrix_bytes"] += ch_bytes
            binfo["folding"] = folded_map[info.key]
            per_proj[info.key] = binfo

            packed_q_bytes += binfo["packed_q_bytes"]
            scale_bytes += binfo["scale_bytes"]
            zp_bytes += binfo["zp_bytes"]
            weighted_bits_sum += b * info.numel

    excluded_bytes = int(param_stats["fp16_excluded_bytes"])
    eligible_total_bytes = packed_q_bytes + scale_bytes + zp_bytes + extra_channel_scale_bytes
    total_packed_bytes = eligible_total_bytes + excluded_bytes
    return {
        "group_size": group_size,
        "zero_point_dtype": "float16",
        "scale_dtype": "float16",
        "pre_rounding_equivalence": pre_rounding_check,
        "eligible_packed_q_bytes": packed_q_bytes,
        "eligible_scale_bytes": scale_bytes,
        "eligible_zp_bytes": zp_bytes,
        "extra_channel_scale_bytes": extra_channel_scale_bytes,
        "eligible_total_bytes": eligible_total_bytes,
        "excluded_fp16_bytes": excluded_bytes,
        "total_packed_bytes": total_packed_bytes,
        "nominal_bits_per_eligible_weight": weighted_bits_sum / param_stats["eligible_params"],
        "effective_bits_per_eligible_weight": (eligible_total_bytes * 8.0) / param_stats["eligible_params"],
        "compression_ratio_vs_dense": param_stats["fp16_unique_bytes"] / total_packed_bytes,
        "bit_assignment": dict(bit_assignment),
        "per_projection": per_proj,
    }


def solve_q3_milp_allocation(
    model: nn.Module,
    sensitivity_table: Dict[str, Dict[int, float]],
    target_total_bytes: int,
    param_stats: Dict[str, int],
    allowed_bits: Tuple[int, ...] = QUANT_BITS_MIXED,
    group_size: int = QUANT_GROUP_SIZE,
) -> Dict[str, Any]:
    """Solve exact Multiple-Choice Knapsack via MILP to assign bits in {2,3,4,8} under packed-byte budget."""
    eligible = enumerate_eligible_projections(model)
    n_proj = len(eligible)
    n_opts = len(allowed_bits)

    excluded_bytes = int(param_stats["fp16_excluded_bytes"])
    eligible_budget = target_total_bytes - excluded_bytes

    costs = np.zeros(n_proj * n_opts, dtype=np.float64)
    byte_weights = np.zeros(n_proj * n_opts, dtype=np.float64)

    for i, (info, _) in enumerate(eligible):
        has_extra = info.proj_name == "o_proj"
        for k, b in enumerate(allowed_bits):
            idx = i * n_opts + k
            costs[idx] = float(sensitivity_table[info.key][b])
            byte_weights[idx] = float(
                compute_projection_packed_bytes(
                    info.out_features,
                    info.in_features,
                    bits=b,
                    extra_fp16_channel_scale=has_extra,
                    group_size=group_size,
                )
            )

    # Constraints:
    # 1) Exactly one bit choice per projection: sum_k x_{i,k} == 1
    # 2) Total eligible packed bytes <= eligible_budget
    A_rows = np.zeros((n_proj + 1, n_proj * n_opts), dtype=np.float64)
    lb = np.zeros(n_proj + 1, dtype=np.float64)
    ub = np.zeros(n_proj + 1, dtype=np.float64)

    for i in range(n_proj):
        A_rows[i, i * n_opts : (i + 1) * n_opts] = 1.0
        lb[i] = 1.0
        ub[i] = 1.0

    A_rows[n_proj, :] = byte_weights
    lb[n_proj] = -np.inf
    ub[n_proj] = float(eligible_budget)

    res = milp(
        c=costs,
        integrality=np.ones(n_proj * n_opts, dtype=np.int32),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A_rows, lb, ub),
    )
    if not res.success:
        raise RuntimeError(f"Q3 MILP failed: {res.message}")

    x_sol = np.rint(res.x).astype(np.int64).reshape(n_proj, n_opts)
    bit_assignment: Dict[str, int] = {}
    predicted_bytes = excluded_bytes
    bit_counts = {b: 0 for b in allowed_bits}

    for i, (info, _) in enumerate(eligible):
        k_chosen = int(np.argmax(x_sol[i]))
        b_chosen = allowed_bits[k_chosen]
        bit_assignment[info.key] = b_chosen
        bit_counts[b_chosen] += 1
        predicted_bytes += int(byte_weights[i * n_opts + k_chosen])

    assert predicted_bytes <= target_total_bytes, (
        f"Budget exceeded: {predicted_bytes} > {target_total_bytes}"
    )
    return {
        "bit_assignment": bit_assignment,
        "bit_histogram": bit_counts,
        "predicted_total_packed_bytes": predicted_bytes,
        "budget_total_packed_bytes": target_total_bytes,
        "objective_value": float(res.fun),
    }


def select_q3_sensitivity_on_dev(
    model: nn.Module,
    base_snap,
    cal: CalibrationArtifacts,
    param_stats: Dict[str, int],
    dev_sequences: List[List[int]],
    budgets_by_bit: Dict[int, int],
    device: str = "cuda:0",
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Select Q3 sensitivity measure (rel_mse vs fisher) strictly on the 32-sequence C4 dev set."""
    candidates: Dict[str, Dict[str, Dict[int, float]]] = {"rel_mse": cal.q3_rel_mse}
    if cal.fisher_diag_err is not None:
        candidates["fisher"] = cal.fisher_diag_err

    records = []
    best_name = None
    best_score = float("inf")

    for name, sens_table in candidates.items():
        per_budget = {}
        nll_sum = 0.0
        for ref_bit in (4, 3):
            restore_layers_state(model, base_snap)
            alloc = solve_q3_milp_allocation(
                model,
                sens_table,
                target_total_bytes=budgets_by_bit[ref_bit],
                param_stats=param_stats,
            )
            qmeta = apply_awq_quantization(
                model,
                bit_assignment=alloc["bit_assignment"],
                awq_scales_by_bit=cal.awq_scales,
                param_stats=param_stats,
                verify_sequences=None,
                ref_scale_bit=ref_bit,
                device=device,
            )
            assert qmeta["total_packed_bytes"] <= budgets_by_bit[ref_bit]
            dev_res = evaluate_dev_perplexity(model, dev_sequences, device=device, batch_size=batch_size)
            per_budget[f"int{ref_bit}"] = {
                "dev_mean_nll": dev_res["mean_nll"],
                "dev_perplexity": dev_res["perplexity"],
                "total_packed_bytes": qmeta["total_packed_bytes"],
                "bit_histogram": alloc["bit_histogram"],
            }
            nll_sum += dev_res["mean_nll"]

        rec = {
            "sensitivity_name": name,
            "mean_dev_nll_int4_int3": nll_sum / 2.0,
            "by_budget": per_budget,
        }
        records.append(rec)
        if rec["mean_dev_nll_int4_int3"] < best_score:
            best_score = rec["mean_dev_nll_int4_int3"]
            best_name = name

    restore_layers_state(model, base_snap)
    assert best_name is not None
    return {
        "selection_criterion": "lowest mean C4 dev NLL across INT4-matched and INT3-matched Q3 allocations on 32-seq dev manifest",
        "selected_sensitivity": best_name,
        "all_candidates": records,
    }
