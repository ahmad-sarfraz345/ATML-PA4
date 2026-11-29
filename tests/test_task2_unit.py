"""Unit tests for Task 2 (Part A tiled attention, Part B masks/gates, Part C KV packing & budgets)."""

from __future__ import annotations

import unittest

import torch

from src.task2.part_a_attention import dense_causal_attention, tiled_online_softmax_attention
from src.task2.part_b_mqar import (
    MQARTransformer,
    build_sparse_mask,
    elu_linear_attention_chunked,
    elu_linear_attention_parallel,
    gated_elu_linear_attention,
)
from src.task2.part_c_kv_cache import (
    compute_hybrid_bytes,
    compute_kv_budget_bytes,
    max_eviction_positions_for_budget,
    max_hybrid_fp16_positions_for_budget,
    pack_and_unpack_kv_benchmark_tensors,
    quantize_kv_tensors,
    unpack_kv_benchmark_tensors,
)


class TestTask2Primitives(unittest.TestCase):
    def test_tiled_matches_dense(self):
        torch.manual_seed(6304)
        q = torch.randn(2, 4, 128, 32)
        k = torch.randn(2, 4, 128, 32)
        v = torch.randn(2, 4, 128, 32)
        ref = dense_causal_attention(q, k, v)
        for br, bc in ((32, 32), (64, 64)):
            out = tiled_online_softmax_attention(q, k, v, br=br, bc=bc)
            self.assertLess((out - ref).abs().max().item(), 1e-5)

    def test_sparse_masks_and_causality(self):
        m_win = build_sparse_mask("window", 256, torch.device("cpu"))
        # Strictly causal
        self.assertFalse(torch.triu(m_win[0, 0], diagonal=1).any().item())
        self.assertEqual(int(m_win[0, 0, 200].sum().item()), 64)

        m_ld = build_sparse_mask("local_dilated", 256, torch.device("cpu"))
        self.assertFalse(torch.triu(m_ld[0, 2], diagonal=1).any().item())
        # Head 2 at position 255 attends to {255, 251, ..., 3} = 64 positions
        self.assertEqual(int(m_ld[0, 2, 255].sum().item()), 64)

    def test_chunked_and_gated_linear_attention_exactness(self):
        torch.manual_seed(6304)
        B, H, T, D = 2, 4, 64, 16
        q = torch.randn(B, H, T, D)
        k = torch.randn(B, H, T, D)
        v = torch.randn(B, H, T, D)

        p_out = elu_linear_attention_parallel(q, k, v)
        c_out = elu_linear_attention_chunked(q, k, v, chunk_size=16)
        self.assertLess((p_out - c_out).abs().max().item(), 1e-5)

        alpha = torch.sigmoid(torch.randn(B, H, T, 1))
        beta = torch.sigmoid(torch.randn(B, H, T, 1))
        g_chunked = gated_elu_linear_attention(q, k, v, alpha, beta, chunk_size=16)

        # Sequential exact reference
        phi_q = torch.nn.functional.elu(q) + 1.0
        phi_k = torch.nn.functional.elu(k) + 1.0
        S = torch.zeros(B, H, D, D)
        z = torch.zeros(B, H, D)
        seq_outs = []
        for t in range(T):
            a_t = alpha[:, :, t, :].unsqueeze(-1)
            b_t = beta[:, :, t, :].unsqueeze(-1)
            S = a_t * S + b_t * (phi_k[:, :, t].unsqueeze(-1) * v[:, :, t].unsqueeze(-2))
            z = alpha[:, :, t, :] * z + beta[:, :, t, :] * phi_k[:, :, t]
            num = torch.einsum("bhd,bhdv->bhv", phi_q[:, :, t], S)
            den = torch.sum(phi_q[:, :, t] * z, dim=-1, keepdim=True).clamp(min=1e-6)
            seq_outs.append(num / den)
        g_seq = torch.stack(seq_outs, dim=2)
        self.assertLess((g_chunked - g_seq).abs().max().item(), 1e-5)

    def test_b3_parameter_budget_within_5pct(self):
        base = MQARTransformer("linear_elu")
        b3 = MQARTransformer("gated_linear")
        p_base = sum(p.numel() for p in base.parameters())
        p_b3 = sum(p.numel() for p in b3.parameters())
        self.assertLess((p_b3 - p_base) / p_base, 0.05)

    def test_kv_quant_packing_and_budgets(self):
        torch.manual_seed(6304)
        B, H_kv, L, D = 1, 2, 130, 128  # includes 2 complete 64-token groups + 2 trailing FP16 tokens
        k = torch.randn(B, H_kv, L, D, dtype=torch.float16)
        v = torch.randn(B, H_kv, L, D, dtype=torch.float16)

        for layout in ("tokenwise", "kivi"):
            kh, vh, b_used = quantize_kv_tensors(k, v, bits=4, layout=layout, verify_packing=True)
            expected_b, _ = compute_kv_budget_bytes(L, n_layers=1, h_kv=H_kv, d_h=D, bits=4)
            self.assertEqual(b_used, expected_b)

            pkg, ser_b = pack_and_unpack_kv_benchmark_tensors(k, v, bits=4, layout=layout)
            self.assertEqual(ser_b, expected_b)
            ku, vu = unpack_kv_benchmark_tensors(pkg, bits=4, layout=layout)
            self.assertTrue(torch.equal(kh, ku))
            self.assertTrue(torch.equal(vh, vu))

        budget_2048, _ = compute_kv_budget_bytes(2048, n_layers=28, h_kv=2, d_h=128, bits=4)
        _, ev_bytes = max_eviction_positions_for_budget(2048, budget_2048, 28, 2, 128)
        self.assertLessEqual(ev_bytes, budget_2048)
        k_hyb, hyb_bytes = max_hybrid_fp16_positions_for_budget(2048, budget_2048, 28, 2, 128)
        self.assertGreaterEqual(k_hyb, 72)
        self.assertLessEqual(hyb_bytes, budget_2048)
        self.assertEqual(compute_hybrid_bytes(k_hyb, 2048, 28, 2, 128), hyb_bytes)

    def test_kv_quant_groups_not_spanning_zero(self):
        """Regression: channel-wise key groups that are all-positive or all-negative (large per-channel
        offsets, as produced by Qwen2.5's k_proj bias) must still reconstruct accurately."""
        torch.manual_seed(6304)
        B, H_kv, L, D = 1, 2, 128, 128
        offsets = torch.linspace(-40.0, 40.0, D)              # every channel shifted far from zero
        k = (torch.randn(B, H_kv, L, D) + offsets).to(torch.float16)
        v = torch.randn(B, H_kv, L, D, dtype=torch.float16)
        # Channel-wise groups see only one channel's small spread -> tight error (the old clamped
        # zero-point gave ~83% here). Token-wise groups span the +/-40 offsets -> coarse but bounded.
        tolerances = {(4, "kivi"): 0.01, (2, "kivi"): 0.05, (4, "tokenwise"): 0.05, (2, "tokenwise"): 0.25}
        for bits in (4, 2):
            for layout in ("tokenwise", "kivi"):
                kh, vh, _ = quantize_kv_tensors(k, v, bits=bits, layout=layout)
                rel = float((kh.float() - k.float()).norm() / k.float().norm())
                tol = tolerances[(bits, layout)]
                self.assertLess(rel, tol, f"bits={bits} layout={layout} rel_err={rel:.4f}")
                pkg, _ = pack_and_unpack_kv_benchmark_tensors(k, v, bits=bits, layout=layout)
                ku, vu = unpack_kv_benchmark_tensors(pkg, bits=bits, layout=layout)
                self.assertTrue(torch.equal(kh, ku) and torch.equal(vh, vu))
        # Token-wise groups dominated by one outlier channel: the grid must stay aligned with zero
        # (a min-anchored grid raised this case's error from ~0.127 to ~0.178 and broke token-wise INT4).
        torch.manual_seed(0)
        ko = torch.randn(1, 1, 64 * 64, 64)
        ko[..., 5] = 60.0
        kh, _, _ = quantize_kv_tensors(ko.half(), ko.half(), bits=4, layout="tokenwise")
        rel = float((kh.float() - ko.half().float()).norm() / ko.half().float().norm())
        self.assertLess(rel, 0.135, f"token-wise outlier group rel_err={rel:.4f}")
        # Constant groups must stay finite and exact.
        kc = torch.full((1, 1, 64, 128), 3.5, dtype=torch.float16)
        kh, vh, _ = quantize_kv_tensors(kc, kc, bits=4, layout="kivi")
        self.assertTrue(torch.isfinite(kh).all() and torch.equal(kh, kc) and torch.equal(vh, kc))


if __name__ == "__main__":
    unittest.main()
