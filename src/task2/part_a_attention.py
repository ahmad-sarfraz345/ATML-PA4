"""Part A: Dense causal attention, online-softmax tiled attention, and PyTorch SDPA benchmarks."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .config import (
    PART_A_B,
    PART_A_DH,
    PART_A_H,
    PART_A_LENGTHS,
    PART_A_PRIMARY_TILE,
    PART_A_REPS,
    PART_A_VERIFY_TILES,
    PART_A_WARMUP,
    SEED,
)


def dense_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Explicit QK^T / sqrt(d) dense causal attention with stable softmax and all-masked guard."""
    L_q, L_k = q.shape[2], k.shape[2]
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale

    if attn_mask is None:
        causal = torch.triu(torch.ones((L_q, L_k), device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
    else:
        scores = scores.masked_fill(~attn_mask, float("-inf"))

    # Stable softmax in FP32; handle all-masked rows cleanly (return 0 instead of NaN)
    all_masked = torch.isneginf(scores).all(dim=-1, keepdim=True)
    scores_f32 = scores.float()
    scores_f32 = scores_f32.masked_fill(all_masked, 0.0)
    probs = F.softmax(scores_f32, dim=-1)
    probs = probs.masked_fill(all_masked, 0.0).to(q.dtype)
    return torch.matmul(probs, v)


def tiled_online_softmax_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    br: int = 64,
    bc: int = 64,
) -> torch.Tensor:
    """Exact causal attention via blockwise online softmax without materializing the L x L matrix.

    Maintains running (m, l, o) in FP32 for numerical stability across tiles.
    Note: when called with autograd enabled in Python, PyTorch retains per-tile intermediates;
    forward-only inference uses O(B * H * (br * bc + L * d)) memory.
    """
    B, H, L, D = q.shape
    scale = 1.0 / math.sqrt(D)
    out_chunks: List[torch.Tensor] = []

    for i_start in range(0, L, br):
        i_end = min(i_start + br, L)
        q_tile = q[:, :, i_start:i_end, :]
        q_len = i_end - i_start

        m = torch.full((B, H, q_len, 1), float("-inf"), device=q.device, dtype=torch.float32)
        ell = torch.zeros((B, H, q_len, 1), device=q.device, dtype=torch.float32)
        o = torch.zeros((B, H, q_len, D), device=q.device, dtype=torch.float32)

        # Causal bound: j_start <= i_end - 1
        j_limit = i_end
        for j_start in range(0, j_limit, bc):
            j_end = min(j_start + bc, j_limit)
            k_tile = k[:, :, j_start:j_end, :]
            v_tile = v[:, :, j_start:j_end, :]

            s_tile = (torch.matmul(q_tile, k_tile.transpose(-1, -2)) * scale).float()
            # Apply causal mask only on tiles overlapping the diagonal
            if j_end > i_start:
                q_idx = torch.arange(i_start, i_end, device=q.device)[:, None]
                k_idx = torch.arange(j_start, j_end, device=q.device)[None, :]
                s_tile = s_tile.masked_fill(k_idx > q_idx, float("-inf"))

            tile_max = s_tile.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m, tile_max)
            # Avoid exp(-inf - -inf) = NaN when all positions in tile are masked
            alpha = torch.where(torch.isfinite(m), torch.exp(m - m_new), torch.zeros_like(m))
            p_tile = torch.where(
                torch.isfinite(s_tile), torch.exp(s_tile - m_new), torch.zeros_like(s_tile)
            )
            ell = alpha * ell + p_tile.sum(dim=-1, keepdim=True)
            o = alpha * o + torch.matmul(p_tile, v_tile.float())
            m = m_new

        out_tile = torch.where(ell > 0, o / ell.clamp(min=1e-12), torch.zeros_like(o))
        out_chunks.append(out_tile.to(q.dtype))

    return torch.cat(out_chunks, dim=2)


def run_part_a_correctness_checks(device: str = "cuda:0") -> Dict[str, Any]:
    """Verify causality perturbation, extreme scores, all-masked edge cases, and cross-tile equality."""
    dev = torch.device(device)
    torch.manual_seed(SEED)
    results: Dict[str, Any] = {}

    # 1) Causality perturbation test at L=128
    q = torch.randn(1, 2, 128, 64, device=dev, dtype=torch.float32)
    k = torch.randn(1, 2, 128, 64, device=dev, dtype=torch.float32)
    v = torch.randn(1, 2, 128, 64, device=dev, dtype=torch.float32)
    k_pert = k.clone()
    v_pert = v.clone()
    k_pert[:, :, 64:, :] += 5.0
    v_pert[:, :, 64:, :] -= 5.0

    o_dense = dense_causal_attention(q, k, v)
    o_dense_pert = dense_causal_attention(q, k_pert, v_pert)
    o_tiled = tiled_online_softmax_attention(q, k, v, br=32, bc=32)
    o_tiled_pert = tiled_online_softmax_attention(q, k_pert, v_pert, br=32, bc=32)

    results["causality_perturbation_max_diff"] = {
        "dense_prefix_0_64": float((o_dense[:, :, :64] - o_dense_pert[:, :, :64]).abs().max().item()),
        "tiled_prefix_0_64": float((o_tiled[:, :, :64] - o_tiled_pert[:, :, :64]).abs().max().item()),
        "dense_suffix_64_128": float((o_dense[:, :, 64:] - o_dense_pert[:, :, 64:]).abs().max().item()),
    }

    # 2) All-masked row edge case
    all_false_mask = torch.zeros((1, 2, 16, 16), device=dev, dtype=torch.bool)
    o_masked = dense_causal_attention(q[:, :, :16], k[:, :, :16], v[:, :, :16], attn_mask=all_false_mask)
    results["all_masked_edge_case"] = {
        "all_finite": bool(torch.isfinite(o_masked).all().item()),
        "max_abs": float(o_masked.abs().max().item()),
    }

    # 3) Extreme-score stability test (logits ~ +/- 500)
    q_ext = q[:, :, :64] * 25.0
    k_ext = k[:, :, :64] * 25.0
    v_ext = v[:, :, :64]
    o_ext_dense = dense_causal_attention(q_ext, k_ext, v_ext)
    o_ext_tiled = tiled_online_softmax_attention(q_ext, k_ext, v_ext, br=32, bc=32)
    results["extreme_score_fp32"] = {
        "dense_finite": bool(torch.isfinite(o_ext_dense).all().item()),
        "tiled_finite": bool(torch.isfinite(o_ext_tiled).all().item()),
        "max_abs_diff": float((o_ext_dense - o_ext_tiled).abs().max().item()),
    }

    # 4) Cross-tile verification at L=512 (FP32 and FP16) vs dense FP32 reference
    q512 = torch.randn(PART_A_B, PART_A_H, 512, PART_A_DH, device=dev, dtype=torch.float32)
    k512 = torch.randn(PART_A_B, PART_A_H, 512, PART_A_DH, device=dev, dtype=torch.float32)
    v512 = torch.randn(PART_A_B, PART_A_H, 512, PART_A_DH, device=dev, dtype=torch.float32)
    ref_out = dense_causal_attention(q512, k512, v512)
    tile_checks = {}
    for dtype_name, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
        tile_checks[dtype_name] = {}
        qd, kd, vd = q512.to(dt), k512.to(dt), v512.to(dt)
        for br, bc in PART_A_VERIFY_TILES:
            out_t = tiled_online_softmax_attention(qd, kd, vd, br=br, bc=bc).float()
            tile_checks[dtype_name][f"{br}x{bc}"] = {
                "max_abs_err_vs_dense_fp32": float((out_t - ref_out).abs().max().item()),
                "mean_abs_err_vs_dense_fp32": float((out_t - ref_out).abs().mean().item()),
            }
    results["tile_size_verification_L512"] = tile_checks
    return results


def _probe_sdpa_backends(device: str) -> Dict[str, Dict[str, Any]]:
    """Test which PyTorch SDPA backends are supported on this GPU for FP16 and FP32."""
    dev = torch.device(device)
    backends = [
        ("flash_attention", SDPBackend.FLASH_ATTENTION),
        ("efficient_attention", SDPBackend.EFFICIENT_ATTENTION),
        ("math", SDPBackend.MATH),
    ]
    report: Dict[str, Dict[str, Any]] = {}
    for dt_name, dt in (("fp16", torch.float16), ("fp32", torch.float32)):
        report[dt_name] = {}
        q = torch.randn(1, 4, 128, 64, device=dev, dtype=dt)
        k = torch.randn(1, 4, 128, 64, device=dev, dtype=dt)
        v = torch.randn(1, 4, 128, 64, device=dev, dtype=dt)
        for bname, backend in backends:
            try:
                with sdpa_kernel(backend):
                    _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                torch.cuda.synchronize(dev)
                report[dt_name][bname] = {"supported": True, "error": None}
            except Exception as exc:
                report[dt_name][bname] = {"supported": False, "error": str(exc)}
    return report


def _time_operator(
    fn,
    dev: torch.device,
    warmup: int = PART_A_WARMUP,
    reps: int = PART_A_REPS,
) -> Dict[str, Any]:
    """Run warmed-up CUDA-synchronized timing and peak memory measurement."""
    torch.cuda.empty_cache()
    try:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        times_ms: List[float] = []
        for _ in range(reps):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
        arr = np.array(times_ms, dtype=np.float64)
        return {
            "status": "ok",
            "reps": reps,
            "mean_ms": float(arr.mean()),
            "std_ms": float(arr.std(ddof=1)),
            "median_ms": float(np.median(arr)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(dev)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(dev)),
        }
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        return {"status": "oom", "error": str(exc)}
    except Exception as exc:
        torch.cuda.empty_cache()
        return {"status": "error", "error": str(exc)}


def run_part_a_benchmarks(device: str = "cuda:0") -> Dict[str, Any]:
    """Execute full Part A experiments (A1, A2, A3) across lengths and dtypes."""
    dev = torch.device(device)
    correctness = run_part_a_correctness_checks(device)
    sdpa_backends = _probe_sdpa_backends(device)
    br, bc = PART_A_PRIMARY_TILE

    rows: List[Dict[str, Any]] = []

    for L in PART_A_LENGTHS:
        torch.manual_seed(SEED + L)
        q_fp32 = torch.randn(PART_A_B, PART_A_H, L, PART_A_DH, device=dev, dtype=torch.float32)
        k_fp32 = torch.randn(PART_A_B, PART_A_H, L, PART_A_DH, device=dev, dtype=torch.float32)
        v_fp32 = torch.randn(PART_A_B, PART_A_H, L, PART_A_DH, device=dev, dtype=torch.float32)
        g_out_fp32 = torch.randn_like(q_fp32)

        # Compute dense FP32 reference output and gradients if feasible
        ref_ok = True
        ref_out = ref_gq = ref_gk = ref_gv = None
        try:
            q_r = q_fp32.clone().requires_grad_(True)
            k_r = k_fp32.clone().requires_grad_(True)
            v_r = v_fp32.clone().requires_grad_(True)
            out_r = dense_causal_attention(q_r, k_r, v_r)
            out_r.backward(g_out_fp32)
            ref_out = out_r.detach()
            ref_gq, ref_gk, ref_gv = q_r.grad.detach(), k_r.grad.detach(), v_r.grad.detach()
            del q_r, k_r, v_r, out_r
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            ref_ok = False
            torch.cuda.empty_cache()

        # Candidate SDPA modes to evaluate
        sdpa_variants: List[Tuple[str, Optional[SDPBackend]]] = [
            ("sdpa_auto", None),
            ("sdpa_efficient", SDPBackend.EFFICIENT_ATTENTION),
            ("sdpa_math", SDPBackend.MATH),
        ]

        for dtype_name, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
            q_dt = q_fp32.to(dt)
            k_dt = k_fp32.to(dt)
            v_dt = v_fp32.to(dt)
            g_dt = g_out_fp32.to(dt)

            ops: List[Tuple[str, Any]] = [
                ("dense_causal", lambda qx, kx, vx: dense_causal_attention(qx, kx, vx)),
                ("tiled_64x64", lambda qx, kx, vx: tiled_online_softmax_attention(qx, kx, vx, br=br, bc=bc)),
            ]
            for sname, backend in sdpa_variants:
                if backend is not None and not sdpa_backends[dtype_name][sname.replace("sdpa_", "") + "_attention" if sname != "sdpa_math" else "math"]["supported"]:
                    continue

                def _make_sdpa(bk):
                    if bk is None:
                        return lambda qx, kx, vx: F.scaled_dot_product_attention(qx, kx, vx, is_causal=True)
                    def _fn(qx, kx, vx):
                        with sdpa_kernel(bk):
                            return F.scaled_dot_product_attention(qx, kx, vx, is_causal=True)
                    return _fn

                ops.append((sname, _make_sdpa(backend)))

            for op_name, op_fn in ops:
                # 1) Numerical agreement vs dense FP32 reference
                err_info: Dict[str, Any] = {"reference_available": ref_ok}
                if ref_ok and ref_out is not None:
                    try:
                        q_t = q_dt.clone().requires_grad_(True)
                        k_t = k_dt.clone().requires_grad_(True)
                        v_t = v_dt.clone().requires_grad_(True)
                        out_t = op_fn(q_t, k_t, v_t)
                        out_t.backward(g_dt)
                        err_info.update(
                            {
                                "out_max_abs_err": float((out_t.detach().float() - ref_out).abs().max().item()),
                                "out_mean_abs_err": float((out_t.detach().float() - ref_out).abs().mean().item()),
                                "grad_q_max_abs_err": float((q_t.grad.float() - ref_gq).abs().max().item()),
                                "grad_k_max_abs_err": float((k_t.grad.float() - ref_gk).abs().max().item()),
                                "grad_v_max_abs_err": float((v_t.grad.float() - ref_gv).abs().max().item()),
                            }
                        )
                        del q_t, k_t, v_t, out_t
                    except torch.cuda.OutOfMemoryError as exc:
                        err_info["error"] = f"OOM during grad check: {exc}"
                    torch.cuda.empty_cache()

                # 2) Forward-only timing & peak VRAM
                def _fwd():
                    with torch.inference_mode():
                        _ = op_fn(q_dt, k_dt, v_dt)

                fwd_bench = _time_operator(_fwd, dev)

                # 3) Forward + Backward timing & peak VRAM
                def _fwdbwd():
                    q_t = q_dt.detach().requires_grad_(True)
                    k_t = k_dt.detach().requires_grad_(True)
                    v_t = v_dt.detach().requires_grad_(True)
                    out_t = op_fn(q_t, k_t, v_t)
                    out_t.backward(g_dt)

                fwdbwd_bench = _time_operator(_fwdbwd, dev)

                rows.append(
                    {
                        "L": L,
                        "dtype": dtype_name,
                        "operator": op_name,
                        "error_vs_dense_fp32": err_info,
                        "forward_only": fwd_bench,
                        "forward_plus_backward": fwdbwd_bench,
                    }
                )
                print(
                    f"[Part A] L={L:4d} {dtype_name} {op_name:15s} | "
                    f"fwd={fwd_bench.get('mean_ms', fwd_bench.get('status'))} | "
                    f"fwdbwd={fwdbwd_bench.get('mean_ms', fwdbwd_bench.get('status'))}",
                    flush=True,
                )

        del ref_out, ref_gq, ref_gk, ref_gv
        torch.cuda.empty_cache()

    return {
        "shape": {"B": PART_A_B, "H": PART_A_H, "dh": PART_A_DH},
        "primary_tile_size": list(PART_A_PRIMARY_TILE),
        "tiled_backward_note": (
            "Python tiled_online_softmax_attention backward uses PyTorch autograd and retains "
            "per-tile intermediates; it is not an IO-aware recomputing FlashAttention kernel."
        ),
        "correctness_checks": correctness,
        "sdpa_backend_support": sdpa_backends,
        "benchmarks": rows,
    }
