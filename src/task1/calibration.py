"""Calibration statistics, Gram-matrix capture, Fisher sensitivity, and layer-output errors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AWQ_ALPHA_GRID, QUANT_BITS_MIXED, QUANT_GROUP_SIZE
from .model_utils import enumerate_eligible_projections


@dataclass
class CalibrationArtifacts:
    """Calibration statistics computed once from the unchanged FP16 model."""

    wanda_col_l2: Dict[str, torch.Tensor]          # [in_features] FP32
    awq_mean_abs_x: Dict[str, torch.Tensor]        # [in_features] FP32
    shortgpt_bi: List[float]                       # 28 floats (1 - mean cosine sim)
    awq_best_alphas: Dict[int, Dict[str, float]]   # bit -> {layer_or_group_key: alpha}
    awq_scales: Dict[int, Dict[str, torch.Tensor]] # bit -> {proj_key: scale[in_features]}
    q3_rel_mse: Dict[str, Dict[int, float]]        # proj_key -> {bit: rel_mse}
    q3_raw_mse: Dict[str, Dict[int, float]]        # proj_key -> {bit: raw_mse}
    p3_recon_err: Dict[float, Dict[str, float]]    # sparsity -> {proj_key: rel_recon_err}
    ref_block_outputs: List[torch.Tensor]          # 28 CPU FP16 tensors [32, 512, hidden]
    fisher_diag_err: Optional[Dict[str, Dict[int, float]]] = None


def _build_causal_mask_and_pos_ids(
    batch_size: int, seq_len: int, device: torch.device, dtype: torch.dtype
):
    pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
    mask = torch.full((seq_len, seq_len), torch.finfo(dtype).min, device=device, dtype=dtype)
    mask = torch.triu(mask, diagonal=1).unsqueeze(0).unsqueeze(0)
    return mask, pos_ids


def _quantize_dequantize_group_asymmetric(
    w: torch.Tensor, bits: int, group_size: int = QUANT_GROUP_SIZE
) -> torch.Tensor:
    """Group-wise asymmetric uniform weight quantization returning FP16-simulated tensor."""
    out_f, in_f = w.shape
    pad = (group_size - (in_f % group_size)) % group_size
    w_f32 = w.float()
    if pad > 0:
        w_f32 = F.pad(w_f32, (0, pad))
    n_groups = w_f32.shape[1] // group_size
    wg = w_f32.view(out_f, n_groups, group_size)

    qmax = (1 << bits) - 1
    w_min = wg.amin(dim=-1, keepdim=True)
    w_max = wg.amax(dim=-1, keepdim=True)
    scale = ((w_max - w_min) / qmax).clamp(min=1e-8).to(torch.float16).float()
    zp = torch.clamp(torch.round(-w_min / scale), 0.0, float(qmax)).to(torch.float16).float()
    q = torch.clamp(torch.round(wg / scale) + zp, 0.0, float(qmax))
    w_hat = (scale * (q - zp)).to(torch.float16).float().view(out_f, -1)
    if pad > 0:
        w_hat = w_hat[:, :in_f]
    return w_hat.to(torch.float16)


def compute_awq_scale_from_act(
    mean_abs_x: torch.Tensor, alpha: float
) -> torch.Tensor:
    """Compute normalized AWQ channel scale s = s_x^alpha / sqrt(max * min)."""
    if alpha == 0.0:
        return torch.ones_like(mean_abs_x, dtype=torch.float32)
    s = mean_abs_x.float().clamp(min=1e-6).pow(alpha)
    norm_factor = torch.sqrt(s.max() * s.min()).clamp(min=1e-8)
    s = (s / norm_factor).clamp(min=1e-4, max=1e4)
    # Round-trip through FP16 so searched scales match serialized/folded precision
    return s.to(torch.float16).float()


def gram_mse(w: torch.Tensor, w_hat: torch.Tensor, gram: torch.Tensor) -> float:
    """Exact ||(W - W_hat) X||_F^2 using Gram matrix G = X X^T."""
    dw = w.float() - w_hat.float()
    return float(torch.sum((dw @ gram) * dw).item())


def gram_output_energy(w: torch.Tensor, gram: torch.Tensor) -> float:
    """Exact ||W X||_F^2 using Gram matrix G = X X^T."""
    wf = w.float()
    return float(torch.sum((wf @ gram) * wf).item())


@torch.inference_mode()
def collect_calibration_artifacts(
    model: nn.Module,
    cal_sequences: List[List[int]],
    device: str = "cuda:0",
    cal_batch_size: int = 4,
    alphas: Tuple[float, ...] = AWQ_ALPHA_GRID,
) -> CalibrationArtifacts:
    """Run blockwise calibration pass over the 128x512 C4 sequences.

    Captures exact Wanda input norms, AWQ mean abs activations, ShortGPT block influence,
    per-layer Gram matrices X X^T for AWQ grid search & P3/Q3 MSE probes, and reference
    32-sequence block outputs for propagated layer-output error evaluation.
    """
    dev = torch.device(device)
    tokens = torch.tensor(cal_sequences, dtype=torch.long)  # [128, 512]
    n_seq, seq_len = tokens.shape

    # Compute initial embedding output [128, 512, hidden] stored on CPU FP16 (~201 MB)
    hidden_chunks = []
    for start in range(0, n_seq, cal_batch_size):
        batch = tokens[start : start + cal_batch_size].to(dev)
        hidden_chunks.append(model.model.embed_tokens(batch).to("cpu", dtype=torch.float16))
    hidden_cpu = torch.cat(hidden_chunks, dim=0)

    wanda_col_l2: Dict[str, torch.Tensor] = {}
    awq_mean_abs_x: Dict[str, torch.Tensor] = {}
    shortgpt_bi: List[float] = []
    awq_best_alphas: Dict[int, Dict[str, float]] = {b: {} for b in QUANT_BITS_MIXED}
    awq_scales: Dict[int, Dict[str, torch.Tensor]] = {b: {} for b in QUANT_BITS_MIXED}
    q3_rel_mse: Dict[str, Dict[int, float]] = {}
    q3_raw_mse: Dict[str, Dict[int, float]] = {}
    p3_recon_err: Dict[float, Dict[str, float]] = {0.50: {}, 0.75: {}}
    ref_block_outputs: List[torch.Tensor] = []

    causal_mask, pos_ids = _build_causal_mask_and_pos_ids(cal_batch_size, seq_len, dev, torch.float16)
    sample_x = hidden_cpu[:cal_batch_size].to(dev)
    pos_emb = model.model.rotary_emb(sample_x, pos_ids)

    n_tokens_total = float(n_seq * seq_len)

    for layer_idx, block in enumerate(model.model.layers):
        # Accumulators for the 4 distinct input spaces in this block
        in_spaces = {
            "qkv": block.self_attn.q_proj.in_features,
            "o": block.self_attn.o_proj.in_features,
            "gu": block.mlp.gate_proj.in_features,
            "down": block.mlp.down_proj.in_features,
        }
        grams = {
            k: torch.zeros((dim, dim), device=dev, dtype=torch.float32)
            for k, dim in in_spaces.items()
        }
        sum_sq = {k: torch.zeros(dim, device=dev, dtype=torch.float32) for k, dim in in_spaces.items()}
        sum_abs = {k: torch.zeros(dim, device=dev, dtype=torch.float32) for k, dim in in_spaces.items()}

        def _make_hook(space_name: str):
            def _hook(_mod, args):
                x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
                grams[space_name].addmm_(x.T, x)
                sum_sq[space_name].add_(torch.sum(x * x, dim=0))
                sum_abs[space_name].add_(torch.sum(x.abs(), dim=0))
            return _hook

        handles = [
            block.self_attn.q_proj.register_forward_pre_hook(_make_hook("qkv")),
            block.self_attn.o_proj.register_forward_pre_hook(_make_hook("o")),
            block.mlp.gate_proj.register_forward_pre_hook(_make_hook("gu")),
            block.mlp.down_proj.register_forward_pre_hook(_make_hook("down")),
        ]

        cos_sum = 0.0
        out_chunks = []
        for start in range(0, n_seq, cal_batch_size):
            x_in = hidden_cpu[start : start + cal_batch_size].to(dev)
            b_cur = x_in.shape[0]
            cm = causal_mask if b_cur == cal_batch_size else _build_causal_mask_and_pos_ids(b_cur, seq_len, dev, torch.float16)[0]
            pe = pos_emb if b_cur == cal_batch_size else model.model.rotary_emb(x_in, torch.arange(seq_len, device=dev).unsqueeze(0).expand(b_cur, -1))
            out = block(x_in, attention_mask=cm, position_ids=pos_ids[:b_cur], position_embeddings=pe)
            if isinstance(out, tuple):
                out = out[0]
            cos = F.cosine_similarity(x_in.float(), out.float(), dim=-1)
            cos_sum += float(cos.sum().item())
            out_chunks.append(out.to("cpu", dtype=torch.float16))

        for h in handles:
            h.remove()

        hidden_cpu = torch.cat(out_chunks, dim=0)
        # Keep first 32 calibration sequences' block outputs for propagated error checks
        ref_block_outputs.append(hidden_cpu[:32].clone())
        shortgpt_bi.append(1.0 - (cos_sum / n_tokens_total))

        # Store per-projection Wanda L2 norms & AWQ mean abs activations
        proj_map = {
            "q_proj": (block.self_attn.q_proj, "qkv"),
            "k_proj": (block.self_attn.k_proj, "qkv"),
            "v_proj": (block.self_attn.v_proj, "qkv"),
            "o_proj": (block.self_attn.o_proj, "o"),
            "gate_proj": (block.mlp.gate_proj, "gu"),
            "up_proj": (block.mlp.up_proj, "gu"),
            "down_proj": (block.mlp.down_proj, "down"),
        }
        for pname, (_, sp) in proj_map.items():
            key = f"L{layer_idx:02d}.{pname}"
            wanda_col_l2[key] = torch.sqrt(sum_sq[sp].clamp(min=1e-12)).cpu()
            awq_mean_abs_x[key] = (sum_abs[sp] / n_tokens_total).cpu()
            q3_rel_mse[key] = {}
            q3_raw_mse[key] = {}

        # 1) AWQ grid search per bit in {2, 3, 4, 8}
        # Shared groups: (q, k, v) share input_layernorm; (gate, up) share post_attention_layernorm;
        # down_proj and o_proj have independent input spaces.
        for b in QUANT_BITS_MIXED:
            # Shared QKV
            s_x_qkv = sum_abs["qkv"] / n_tokens_total
            best_a_qkv, best_err_qkv, best_s_qkv = 0.0, float("inf"), None
            for a in alphas:
                s = compute_awq_scale_from_act(s_x_qkv, a)
                err = 0.0
                for pname in ("q_proj", "k_proj", "v_proj"):
                    w = proj_map[pname][0].weight.data
                    w_hat = _quantize_dequantize_group_asymmetric(w.float() * s.unsqueeze(0), b) / s.unsqueeze(0)
                    err += gram_mse(w, w_hat, grams["qkv"])
                if err < best_err_qkv:
                    best_err_qkv, best_a_qkv, best_s_qkv = err, a, s
            awq_best_alphas[b][f"L{layer_idx:02d}.qkv"] = best_a_qkv
            for pname in ("q_proj", "k_proj", "v_proj"):
                key = f"L{layer_idx:02d}.{pname}"
                awq_scales[b][key] = best_s_qkv.cpu()
                w = proj_map[pname][0].weight.data
                w_hat = _quantize_dequantize_group_asymmetric(w.float() * best_s_qkv.unsqueeze(0), b) / best_s_qkv.unsqueeze(0)
                mse = gram_mse(w, w_hat, grams["qkv"])
                e0 = max(gram_output_energy(w, grams["qkv"]), 1e-12)
                q3_raw_mse[key][b] = mse
                q3_rel_mse[key][b] = mse / e0

            # Independent o_proj
            s_x_o = sum_abs["o"] / n_tokens_total
            best_a_o, best_err_o, best_s_o = 0.0, float("inf"), None
            w_o = block.self_attn.o_proj.weight.data
            for a in alphas:
                s = compute_awq_scale_from_act(s_x_o, a)
                w_hat = _quantize_dequantize_group_asymmetric(w_o.float() * s.unsqueeze(0), b) / s.unsqueeze(0)
                err = gram_mse(w_o, w_hat, grams["o"])
                if err < best_err_o:
                    best_err_o, best_a_o, best_s_o = err, a, s
            key_o = f"L{layer_idx:02d}.o_proj"
            awq_best_alphas[b][key_o] = best_a_o
            awq_scales[b][key_o] = best_s_o.cpu()
            e0_o = max(gram_output_energy(w_o, grams["o"]), 1e-12)
            q3_raw_mse[key_o][b] = best_err_o
            q3_rel_mse[key_o][b] = best_err_o / e0_o

            # Independent down_proj (search first; folding into up_proj happens during model quantization)
            s_x_d = sum_abs["down"] / n_tokens_total
            best_a_d, best_err_d, best_s_d = 0.0, float("inf"), None
            w_d = block.mlp.down_proj.weight.data
            for a in alphas:
                s = compute_awq_scale_from_act(s_x_d, a)
                w_hat = _quantize_dequantize_group_asymmetric(w_d.float() * s.unsqueeze(0), b) / s.unsqueeze(0)
                err = gram_mse(w_d, w_hat, grams["down"])
                if err < best_err_d:
                    best_err_d, best_a_d, best_s_d = err, a, s
            key_d = f"L{layer_idx:02d}.down_proj"
            awq_best_alphas[b][key_d] = best_a_d
            awq_scales[b][key_d] = best_s_d.cpu()
            e0_d = max(gram_output_energy(w_d, grams["down"]), 1e-12)
            q3_raw_mse[key_d][b] = best_err_d
            q3_rel_mse[key_d][b] = best_err_d / e0_d

            # Shared Gate/Up (using up_proj with folded down_proj scale for accurate joint MSE)
            s_x_gu = sum_abs["gu"] / n_tokens_total
            w_g = block.mlp.gate_proj.weight.data
            w_u_folded = block.mlp.up_proj.weight.data.float() / best_s_d.view(-1, 1)
            best_a_gu, best_err_gu, best_s_gu = 0.0, float("inf"), None
            for a in alphas:
                s = compute_awq_scale_from_act(s_x_gu, a)
                wg_hat = _quantize_dequantize_group_asymmetric(w_g.float() * s.unsqueeze(0), b) / s.unsqueeze(0)
                wu_hat = _quantize_dequantize_group_asymmetric(w_u_folded * s.unsqueeze(0), b) / s.unsqueeze(0)
                err = gram_mse(w_g, wg_hat, grams["gu"]) + gram_mse(w_u_folded, wu_hat, grams["gu"])
                if err < best_err_gu:
                    best_err_gu, best_a_gu, best_s_gu = err, a, s
            awq_best_alphas[b][f"L{layer_idx:02d}.gu"] = best_a_gu
            for pname, w_ref in (("gate_proj", w_g.float()), ("up_proj", w_u_folded)):
                key = f"L{layer_idx:02d}.{pname}"
                awq_scales[b][key] = best_s_gu.cpu()
                w_hat = _quantize_dequantize_group_asymmetric(w_ref * best_s_gu.unsqueeze(0), b) / best_s_gu.unsqueeze(0)
                mse = gram_mse(w_ref, w_hat, grams["gu"])
                e0 = max(gram_output_energy(w_ref, grams["gu"]), 1e-12)
                q3_raw_mse[key][b] = mse
                q3_rel_mse[key][b] = mse / e0

        # 2) P3 Wanda reconstruction error probe at s in {0.50, 0.75}
        for s_ref in (0.50, 0.75):
            for pname, (mod, sp) in proj_map.items():
                key = f"L{layer_idx:02d}.{pname}"
                w = mod.weight.data
                col_norm = torch.sqrt(sum_sq[sp].clamp(min=1e-12))
                score = w.abs().float() * col_norm.unsqueeze(0)
                k_prune = int(round(s_ref * w.shape[1]))
                thresh = torch.kthvalue(score, k_prune, dim=1, keepdim=True).values
                # Break ties deterministically via topk smallest
                _, idx = torch.topk(score, k_prune, dim=1, largest=False)
                w_pruned = w.clone()
                w_pruned.scatter_(1, idx, 0.0)
                mse = gram_mse(w, w_pruned, grams[sp])
                e0 = max(gram_output_energy(w, grams[sp]), 1e-12)
                p3_recon_err[s_ref][key] = mse / e0

        del grams, sum_sq, sum_abs
        torch.cuda.empty_cache()

    return CalibrationArtifacts(
        wanda_col_l2=wanda_col_l2,
        awq_mean_abs_x=awq_mean_abs_x,
        shortgpt_bi=shortgpt_bi,
        awq_best_alphas=awq_best_alphas,
        awq_scales=awq_scales,
        q3_rel_mse=q3_rel_mse,
        q3_raw_mse=q3_raw_mse,
        p3_recon_err=p3_recon_err,
        ref_block_outputs=ref_block_outputs,
    )


def compute_diagonal_fisher_q3_sensitivity(
    model: nn.Module,
    cal_sequences: List[List[int]],
    awq_scales: Dict[int, Dict[str, torch.Tensor]],
    num_seqs: int = 64,
    device: str = "cuda:0",
) -> Dict[str, Dict[int, float]]:
    """Compute diagonal-Fisher weighted quantization error 0.5 * sum(F_ij * (W_hat - W)^2)."""
    dev = torch.device(device)
    eligible = enumerate_eligible_projections(model)

    # Enable grads ONLY for the 196 eligible weight tensors
    for p in model.parameters():
        p.requires_grad_(False)
    for _, mod in eligible:
        mod.weight.requires_grad_(True)

    fisher_cpu: Dict[str, torch.Tensor] = {
        info.key: torch.zeros((info.out_features, info.in_features), dtype=torch.float32)
        for info, _ in eligible
    }

    seqs = cal_sequences[:num_seqs]
    model.zero_grad(set_to_none=True)
    for seq in seqs:
        ids = torch.tensor(seq, dtype=torch.long, device=dev).unsqueeze(0)
        with torch.enable_grad():
            logits = model(input_ids=ids, use_cache=False).logits
            shift_logits = logits[:, :-1, :].float()
            shift_labels = ids[:, 1:]
            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                reduction="mean",
            )
            loss.backward()
        for info, mod in eligible:
            if mod.weight.grad is not None:
                fisher_cpu[info.key].add_(mod.weight.grad.detach().float().pow(2).cpu())
                mod.weight.grad = None

    for _, mod in eligible:
        mod.weight.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

    fisher_err: Dict[str, Dict[int, float]] = {}
    inv_n = 1.0 / float(len(seqs))
    for info, mod in eligible:
        f_mat = fisher_cpu[info.key].to(dev) * inv_n
        w = mod.weight.data
        fisher_err[info.key] = {}
        for b in QUANT_BITS_MIXED:
            s = awq_scales[b][info.key].to(dev)
            w_hat = _quantize_dequantize_group_asymmetric(w.float() * s.unsqueeze(0), b) / s.unsqueeze(0)
            dw2 = (w.float() - w_hat.float()).pow(2)
            fisher_err[info.key][b] = float(0.5 * torch.sum(f_mat * dw2).item())
        del f_mat

    del fisher_cpu
    torch.cuda.empty_cache()
    return fisher_err


@torch.inference_mode()
def measure_calibration_layer_error(
    model: nn.Module,
    cal_sequences: List[List[int]],
    ref_block_outputs: List[torch.Tensor],
    device: str = "cuda:0",
    batch_size: int = 4,
) -> Dict[str, Any]:
    """Measure propagated block-output error of a compressed model on the first 32 calibration seqs."""
    dev = torch.device(device)
    tokens = torch.tensor(cal_sequences[:32], dtype=torch.long)
    n_seq = tokens.shape[0]
    n_layers = len(model.model.layers)

    sq_err_sum = [0.0] * n_layers
    sq_ref_sum = [0.0] * n_layers
    elem_count = 0

    for start in range(0, n_seq, batch_size):
        batch = tokens[start : start + batch_size].to(dev)
        captured: List[torch.Tensor] = []

        def _make_out_hook(idx: int):
            def _hook(_mod, _args, out):
                t = out[0] if isinstance(out, tuple) else out
                captured.append(t.detach())
            return _hook

        handles = [block.register_forward_hook(_make_out_hook(i)) for i, block in enumerate(model.model.layers)]
        _ = model(input_ids=batch, use_cache=False)
        for h in handles:
            h.remove()

        elem_count += batch.numel() * model.config.hidden_size
        for l_idx, comp_out in enumerate(captured):
            ref = ref_block_outputs[l_idx][start : start + batch.shape[0]].to(dev).float()
            diff = comp_out.float() - ref
            sq_err_sum[l_idx] += float(torch.sum(diff * diff).item())
            sq_ref_sum[l_idx] += float(torch.sum(ref * ref).item())

    per_layer_mse = [se / elem_count for se in sq_err_sum]
    per_layer_rel_l2 = [
        (se / max(sr, 1e-12)) ** 0.5 for se, sr in zip(sq_err_sum, sq_ref_sum)
    ]
    return {
        "num_sequences": n_seq,
        "per_layer_mse": per_layer_mse,
        "per_layer_rel_l2": per_layer_rel_l2,
        "mean_layer_rel_l2": sum(per_layer_rel_l2) / n_layers,
        "final_layer_rel_l2": per_layer_rel_l2[-1],
        "final_layer_mse": per_layer_mse[-1],
    }
