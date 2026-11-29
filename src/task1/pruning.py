"""Pruning algorithms (P1 Magnitude, P2 Wanda, P3 Nonuniform, 2:4 diagnostic) and sparse accounting."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .calibration import CalibrationArtifacts
from .config import P3_MAX_SPARSITY, P3_MIN_SPARSITY, P3_SPARSITIES
from .evaluation import evaluate_dev_perplexity
from .model_utils import enumerate_eligible_projections, restore_layers_state


def _prune_matrix_per_row(weight: torch.Tensor, score: torch.Tensor, target_zeros: int) -> int:
    """Zero out `target_zeros` smallest-scored entries distributed uniformly across output rows."""
    out_f, in_f = weight.shape
    total = out_f * in_f
    if target_zeros <= 0:
        return 0
    if target_zeros >= total:
        weight.zero_()
        return total

    k_base = target_zeros // out_f
    rem = target_zeros % out_f
    if rem == 0:
        _, idx = torch.topk(score, k_base, dim=1, largest=False)
        weight.scatter_(1, idx, 0.0)
    else:
        # First `rem` rows drop k_base + 1 weights; remaining rows drop k_base weights
        if k_base > 0:
            _, idx_lo = torch.topk(score[rem:], k_base, dim=1, largest=False)
            weight[rem:].scatter_(1, idx_lo, 0.0)
        _, idx_hi = torch.topk(score[:rem], k_base + 1, dim=1, largest=False)
        weight[:rem].scatter_(1, idx_hi, 0.0)
    return target_zeros


def apply_uniform_pruning(
    model: nn.Module,
    sparsity: float,
    method: str,
    wanda_col_l2: Dict[str, torch.Tensor] | None = None,
    collect_wanda_stats: bool = False,
) -> Dict[str, Any]:
    """Apply P1 (magnitude) or P2 (wanda) unstructured per-output-row pruning."""
    assert method in ("magnitude", "wanda")
    eligible = enumerate_eligible_projections(model)
    per_proj: Dict[str, Dict[str, Any]] = {}
    wanda_stats: Dict[str, Dict[str, float]] = {}

    total_eligible = 0
    total_zeros = 0

    with torch.no_grad():
        for info, mod in eligible:
            w = mod.weight.data
            if method == "magnitude":
                score = w.abs().float()
            else:
                assert wanda_col_l2 is not None
                col_l2 = wanda_col_l2[info.key].to(device=w.device, dtype=torch.float32)
                score = w.abs().float() * col_l2.unsqueeze(0)
                if collect_wanda_stats:
                    mean_s = float(score.mean().item())
                    std_s = float(score.std().item())
                    wanda_stats[info.key] = {
                        "mean": mean_s,
                        "std": std_s,
                        "max": float(score.max().item()),
                        "outlier_ratio_5x": float((score > 5.0 * mean_s).float().mean().item()),
                        "outlier_ratio_3x": float((score > 3.0 * mean_s).float().mean().item()),
                    }

            target_zeros = int(round(sparsity * info.numel))
            _prune_matrix_per_row(w, score, target_zeros)
            actual_zeros = int((w == 0).sum().item())
            actual_nnz = info.numel - actual_zeros

            total_eligible += info.numel
            total_zeros += actual_zeros
            per_proj[info.key] = {
                "numel": info.numel,
                "target_zeros": target_zeros,
                "actual_zeros": actual_zeros,
                "actual_nnz": actual_nnz,
                "sparsity": actual_zeros / info.numel,
            }

    return {
        "method": method,
        "target_sparsity": sparsity,
        "total_eligible": total_eligible,
        "total_zeros": total_zeros,
        "total_nnz": total_eligible - total_zeros,
        "achieved_sparsity": total_zeros / total_eligible,
        "nonzero_fraction": (total_eligible - total_zeros) / total_eligible,
        "per_projection": per_proj,
        "wanda_stats": wanda_stats if collect_wanda_stats else None,
    }


def apply_2to4_wanda_pruning(
    model: nn.Module,
    wanda_col_l2: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    """Apply 2:4 structured sparsity along contiguous groups of 4 input channels using Wanda score."""
    eligible = enumerate_eligible_projections(model)
    total_eligible = 0
    total_zeros = 0
    per_proj: Dict[str, Dict[str, Any]] = {}

    with torch.no_grad():
        for info, mod in eligible:
            w = mod.weight.data
            out_f, in_f = w.shape
            if in_f % 4 != 0:
                raise ValueError(f"{info.key}: in_features={in_f} not divisible by 4")
            col_l2 = wanda_col_l2[info.key].to(device=w.device, dtype=torch.float32)
            score = w.abs().float() * col_l2.unsqueeze(0)

            s_grp = score.view(out_f, in_f // 4, 4)
            # Zero the 2 lowest-scored weights in each group of 4
            _, drop_idx = torch.topk(s_grp, 2, dim=-1, largest=False)
            w_grp = w.view(out_f, in_f // 4, 4)
            w_grp.scatter_(-1, drop_idx, 0.0)

            actual_zeros = int((w == 0).sum().item())
            total_eligible += info.numel
            total_zeros += actual_zeros
            per_proj[info.key] = {
                "numel": info.numel,
                "actual_zeros": actual_zeros,
                "actual_nnz": info.numel - actual_zeros,
                "sparsity": actual_zeros / info.numel,
            }

    return {
        "method": "wanda_2to4",
        "target_sparsity": 0.50,
        "total_eligible": total_eligible,
        "total_zeros": total_zeros,
        "total_nnz": total_eligible - total_zeros,
        "achieved_sparsity": total_zeros / total_eligible,
        "nonzero_fraction": (total_eligible - total_zeros) / total_eligible,
        "per_projection": per_proj,
    }


def compute_nonuniform_sparsity_allocation(
    unit_sensitivities: List[Tuple[str, int, float]],
    target_sparsity: float,
    lam: float,
    target_total_zeros: int,
    s_min: float = P3_MIN_SPARSITY,
    s_max: float = P3_MAX_SPARSITY,
    unit_zero_bounds: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[Dict[str, float], Dict[str, int]]:
    """Map unit sensitivity values (higher = more sensitive = less pruning) to exact sparsities.

    Uses z-score linear allocation clipped to [s_min, s_max] with bisection for budget
    conservation and integer residual adjustment so sum(zeros) == target_total_zeros exactly.

    `unit_zero_bounds` gives each unit's exact integer [min, max] zero count. For block units it
    must be the sum of the member projections' integer bounds: ceil/floor of s * numel at block
    level can exceed what the projections can hold (by 2 zeros at s=0.85 for Qwen2.5-1.5B), which
    previously made the projection expansion loop forever.
    """
    keys = [k for k, _, _ in unit_sensitivities]
    numels = np.array([n for _, n, _ in unit_sensitivities], dtype=np.int64)
    sens = np.array([s for _, _, s in unit_sensitivities], dtype=np.float64)

    std = float(sens.std())
    z = (sens - sens.mean()) / max(std, 1e-12)

    # Bisection on shift delta so sum(numels * clip(target - lam*z + delta, s_min, s_max)) == target_total_zeros
    lo, hi = -1.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s_vec = np.clip(target_sparsity - lam * z + mid, s_min, s_max)
        if float(np.sum(numels * s_vec)) < float(target_total_zeros):
            lo = mid
        else:
            hi = mid
    s_vec = np.clip(target_sparsity - lam * z + 0.5 * (lo + hi), s_min, s_max)

    if unit_zero_bounds is not None:
        min_zeros = np.array([b[0] for b in unit_zero_bounds], dtype=np.int64)
        max_zeros = np.array([b[1] for b in unit_zero_bounds], dtype=np.int64)
    else:
        min_zeros = np.ceil(s_min * numels).astype(np.int64)
        max_zeros = np.floor(s_max * numels).astype(np.int64)
    if not int(min_zeros.sum()) <= target_total_zeros <= int(max_zeros.sum()):
        raise ValueError(
            f"target_total_zeros={target_total_zeros} outside feasible [{int(min_zeros.sum())}, {int(max_zeros.sum())}]"
        )
    z_int = np.clip(np.round(numels * s_vec).astype(np.int64), min_zeros, max_zeros)

    # Exact integer residual adjustment
    residual = int(target_total_zeros - int(z_int.sum()))
    if residual != 0:
        step = 1 if residual > 0 else -1
        # Prioritize units furthest from the clipping bounds
        candidates = list(range(len(keys)))
        candidates.sort(
            key=lambda i: (max_zeros[i] - z_int[i]) if step > 0 else (z_int[i] - min_zeros[i]),
            reverse=True,
        )
        idx_pos = 0
        since_progress = 0
        while residual != 0:
            i = candidates[idx_pos % len(candidates)]
            if (step > 0 and z_int[i] < max_zeros[i]) or (step < 0 and z_int[i] > min_zeros[i]):
                z_int[i] += step
                residual -= step
                since_progress = 0
            else:
                since_progress += 1
                if since_progress > len(candidates):   # feasibility was checked above; guard anyway
                    raise RuntimeError("P3 residual adjustment cannot make progress")
            idx_pos += 1

    assert int(z_int.sum()) == target_total_zeros
    sparsity_map = {k: float(z_int[i] / numels[i]) for i, k in enumerate(keys)}
    zeros_map = {k: int(z_int[i]) for i, k in enumerate(keys)}
    return sparsity_map, zeros_map


def build_p3_unit_sensitivities(
    model: nn.Module,
    cal: CalibrationArtifacts,
    wanda_stats: Dict[str, Dict[str, float]],
    scheme: str,
    target_sparsity: float,
) -> Tuple[str, List[Tuple[str, int, float]]]:
    """Build (unit_id, numel, sensitivity) list for candidate P3 schemes.

    Higher sensitivity means MORE important -> receives LOWER sparsity.
    """
    eligible = enumerate_eligible_projections(model)
    if scheme == "owl_block":
        # Block-level outlier ratio (Yin et al., 2024): fraction of weights > 5x layer mean Wanda score
        units = []
        for l_idx in range(len(model.model.layers)):
            block_items = [(info, mod) for info, mod in eligible if info.layer_idx == l_idx]
            block_numel = sum(info.numel for info, _ in block_items)
            outlier_weighted = sum(
                wanda_stats[info.key]["outlier_ratio_5x"] * info.numel for info, _ in block_items
            )
            units.append((f"L{l_idx:02d}", block_numel, outlier_weighted / block_numel))
        return "block", units

    if scheme == "owl_proj":
        units = [
            (info.key, info.numel, wanda_stats[info.key]["outlier_ratio_5x"])
            for info, _ in eligible
        ]
        return "projection", units

    if scheme == "shortgpt_block":
        # Block Influence BI = 1 - cos(in, out); larger BI = more sensitive block
        units = []
        for l_idx in range(len(model.model.layers)):
            block_numel = sum(info.numel for info, _ in eligible if info.layer_idx == l_idx)
            units.append((f"L{l_idx:02d}", block_numel, cal.shortgpt_bi[l_idx]))
        return "block", units

    if scheme == "recon_proj":
        # Relative calibration output reconstruction error under Wanda pruning at target_sparsity
        # Use log(rel_err) so exponential dynamic range across layers maps smoothly to linear sparsity
        err_map = cal.p3_recon_err[target_sparsity]
        units = [
            (info.key, info.numel, math.log10(max(err_map[info.key], 1e-12)))
            for info, _ in eligible
        ]
        return "projection", units

    raise ValueError(f"Unknown P3 scheme: {scheme}")


def unit_integer_zero_bounds(
    model: nn.Module,
    unit_granularity: str,
    unit_keys: List[str],
    s_min: float = P3_MIN_SPARSITY,
    s_max: float = P3_MAX_SPARSITY,
) -> List[Tuple[int, int]]:
    """Exact integer [min, max] zeroed weights per allocation unit, consistent with the per-projection
    bounds used when a block unit is expanded (sum over the block's projections)."""
    eligible = enumerate_eligible_projections(model)
    proj_bounds = {info.key: (int(math.ceil(s_min * info.numel)), int(math.floor(s_max * info.numel)))
                   for info, _ in eligible}
    if unit_granularity == "projection":
        return [proj_bounds[k] for k in unit_keys]
    out = []
    for k in unit_keys:
        l_idx = int(k[1:])
        members = [proj_bounds[info.key] for info, _ in eligible if info.layer_idx == l_idx]
        out.append((sum(b[0] for b in members), sum(b[1] for b in members)))
    return out


def expand_unit_zeros_to_projections(
    model: nn.Module,
    unit_granularity: str,
    zeros_map: Dict[str, int],
    s_min: float = P3_MIN_SPARSITY,
    s_max: float = P3_MAX_SPARSITY,
) -> Dict[str, int]:
    """Expand block-level or projection-level zero counts to exact per-projection zero counts."""
    eligible = enumerate_eligible_projections(model)
    if unit_granularity == "projection":
        return dict(zeros_map)

    proj_zeros: Dict[str, int] = {}
    for l_idx in range(len(model.model.layers)):
        b_key = f"L{l_idx:02d}"
        b_target = zeros_map[b_key]
        block_items = [info for info, _ in eligible if info.layer_idx == l_idx]
        b_numel = sum(info.numel for info in block_items)
        b_sparsity = b_target / b_numel

        min_z = [int(math.ceil(s_min * info.numel)) for info in block_items]
        max_z = [int(math.floor(s_max * info.numel)) for info in block_items]
        z_alloc = [
            max(min_z[i], min(max_z[i], int(round(b_sparsity * info.numel))))
            for i, info in enumerate(block_items)
        ]
        if not sum(min_z) <= b_target <= sum(max_z):
            raise ValueError(f"{b_key}: block target {b_target} outside per-projection bounds "
                             f"[{sum(min_z)}, {sum(max_z)}]")
        rem = b_target - sum(z_alloc)
        step = 1 if rem > 0 else -1
        idx = 0
        since_progress = 0
        while rem != 0:
            j = idx % len(block_items)
            if (step > 0 and z_alloc[j] < max_z[j]) or (step < 0 and z_alloc[j] > min_z[j]):
                z_alloc[j] += step
                rem -= step
                since_progress = 0
            else:
                since_progress += 1
                if since_progress > len(block_items):
                    raise RuntimeError(f"{b_key}: projection expansion cannot make progress")
            idx += 1
        for info, z_val in zip(block_items, z_alloc):
            proj_zeros[info.key] = z_val
    return proj_zeros


def apply_nonuniform_wanda_pruning(
    model: nn.Module,
    cal: CalibrationArtifacts,
    wanda_stats: Dict[str, Dict[str, float]],
    scheme: str,
    lam: float,
    target_sparsity: float,
    target_total_zeros: int,
) -> Dict[str, Any]:
    """Apply P3 nonuniform Wanda pruning with exact total zero-weight matching."""
    granularity, units = build_p3_unit_sensitivities(model, cal, wanda_stats, scheme, target_sparsity)
    unit_sparsity_map, unit_zeros_map = compute_nonuniform_sparsity_allocation(
        units, target_sparsity=target_sparsity, lam=lam, target_total_zeros=target_total_zeros,
        unit_zero_bounds=unit_integer_zero_bounds(model, granularity, [k for k, _, _ in units]),
    )
    proj_zeros_map = expand_unit_zeros_to_projections(model, granularity, unit_zeros_map)

    eligible = enumerate_eligible_projections(model)
    total_eligible = 0
    total_zeros = 0
    per_proj: Dict[str, Dict[str, Any]] = {}

    with torch.no_grad():
        for info, mod in eligible:
            w = mod.weight.data
            col_l2 = cal.wanda_col_l2[info.key].to(device=w.device, dtype=torch.float32)
            score = w.abs().float() * col_l2.unsqueeze(0)
            z_target = proj_zeros_map[info.key]
            _prune_matrix_per_row(w, score, z_target)
            actual_zeros = int((w == 0).sum().item())
            total_eligible += info.numel
            total_zeros += actual_zeros
            per_proj[info.key] = {
                "numel": info.numel,
                "target_zeros": z_target,
                "actual_zeros": actual_zeros,
                "actual_nnz": info.numel - actual_zeros,
                "sparsity": actual_zeros / info.numel,
            }

    assert total_zeros == target_total_zeros, f"Mismatch: {total_zeros} vs {target_total_zeros}"
    return {
        "method": f"p3_{scheme}_lam{lam}",
        "scheme": scheme,
        "lambda": lam,
        "allocation_unit": granularity,
        "target_sparsity": target_sparsity,
        "total_eligible": total_eligible,
        "total_zeros": total_zeros,
        "total_nnz": total_eligible - total_zeros,
        "achieved_sparsity": total_zeros / total_eligible,
        "nonzero_fraction": (total_eligible - total_zeros) / total_eligible,
        "unit_sensitivities": {k: float(s) for k, _, s in units},
        "unit_sparsities": unit_sparsity_map,
        "per_projection": per_proj,
    }


def select_p3_rule_on_dev(
    model: nn.Module,
    base_snap,
    cal: CalibrationArtifacts,
    wanda_stats: Dict[str, Dict[str, float]],
    dev_sequences: List[List[int]],
    target_zeros_by_sparsity: Dict[float, int],
    device: str = "cuda:0",
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Select P3 sensitivity scheme + lambda strictly on the 32-sequence C4 dev manifest."""
    candidates = []
    for scheme in ("owl_block", "owl_proj", "shortgpt_block", "recon_proj"):
        for lam in (0.05, 0.10, 0.15):
            candidates.append((scheme, lam))

    records = []
    best_record = None
    best_score = float("inf")

    for scheme, lam in candidates:
        per_sp = {}
        nll_sum = 0.0
        for sp in P3_SPARSITIES:
            restore_layers_state(model, base_snap)
            prune_meta = apply_nonuniform_wanda_pruning(
                model,
                cal,
                wanda_stats,
                scheme=scheme,
                lam=lam,
                target_sparsity=sp,
                target_total_zeros=target_zeros_by_sparsity[sp],
            )
            dev_res = evaluate_dev_perplexity(model, dev_sequences, device=device, batch_size=batch_size)
            per_sp[str(sp)] = {
                "dev_mean_nll": dev_res["mean_nll"],
                "dev_perplexity": dev_res["perplexity"],
                "achieved_sparsity": prune_meta["achieved_sparsity"],
            }
            nll_sum += dev_res["mean_nll"]

        rec = {
            "scheme": scheme,
            "lambda": lam,
            "mean_dev_nll_50_75": nll_sum / len(P3_SPARSITIES),
            "by_sparsity": per_sp,
        }
        records.append(rec)
        if rec["mean_dev_nll_50_75"] < best_score:
            best_score = rec["mean_dev_nll_50_75"]
            best_record = rec

    restore_layers_state(model, base_snap)
    assert best_record is not None
    return {
        "selection_criterion": "lowest mean C4 dev NLL across 50% and 75% sparsity on 32-seq dev manifest",
        "selected": best_record,
        "all_candidates": records,
    }


def compute_sparse_storage_bytes(
    pruning_meta: Dict[str, Any],
    param_stats: Dict[str, int],
) -> Dict[str, Any]:
    """Compute exact unstructured 16-bit sparse storage (1 mask bit/weight + 16 bits/nonzero, byte-aligned).

    Also computes dense FP16 baseline alongside it.
    """
    mask_bytes = 0
    nz_value_bytes = 0
    for proj_info in pruning_meta["per_projection"].values():
        m = int(proj_info["numel"])
        nnz = int(proj_info["actual_nnz"])
        mask_bytes += (m + 7) // 8
        nz_value_bytes += 2 * nnz

    excluded_bytes = int(param_stats["fp16_excluded_bytes"])
    eligible_sparse_bytes = mask_bytes + nz_value_bytes
    total_sparse_bytes = eligible_sparse_bytes + excluded_bytes
    dense_bytes = int(param_stats["fp16_unique_bytes"])

    return {
        "storage_format": "1bit_mask_per_eligible_weight_plus_fp16_nonzero_matrix_byte_aligned",
        "dense_fp16_total_bytes": dense_bytes,
        "eligible_mask_bytes": mask_bytes,
        "eligible_nonzero_bytes": nz_value_bytes,
        "eligible_sparse_bytes": eligible_sparse_bytes,
        "excluded_fp16_bytes": excluded_bytes,
        "total_sparse_bytes": total_sparse_bytes,
        "compression_ratio_vs_dense": dense_bytes / total_sparse_bytes,
        "effective_bits_per_eligible_weight": (eligible_sparse_bytes * 8.0) / param_stats["eligible_params"],
    }
