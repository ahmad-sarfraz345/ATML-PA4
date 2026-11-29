"""Unit tests for Task 1 quantization bit-packing, byte accounting, pruning, and bootstrap stats."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn as nn

from src.task1.model_utils import count_model_parameters
from src.task1.model_utils import enumerate_eligible_projections
from src.task1.pruning import (
    compute_nonuniform_sparsity_allocation,
    compute_sparse_storage_bytes,
    expand_unit_zeros_to_projections,
    unit_integer_zero_bounds,
)
from src.task1.quantization import (
    compute_projection_packed_bytes,
    pack_uint_values,
    quantize_matrix_groupwise,
    solve_q3_milp_allocation,
    unpack_uint_values,
)
from src.task1.stats import paired_bootstrap_hellaswag_diff, paired_bootstrap_perplexity_diff


class _DummyAttn(nn.Module):
    def __init__(self, d=128, kv=128):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=True)
        self.k_proj = nn.Linear(d, kv, bias=True)
        self.v_proj = nn.Linear(d, kv, bias=True)
        self.o_proj = nn.Linear(d, d, bias=False)


class _DummyMLP(nn.Module):
    def __init__(self, d=128, inter=256):
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)


class _DummyBlock(nn.Module):
    def __init__(self, d=128, inter=256):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d)
        self.self_attn = _DummyAttn(d, d)
        self.post_attention_layernorm = nn.LayerNorm(d)
        self.mlp = _DummyMLP(d, inter)


class _DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(64, 128)
        self.model.layers = nn.ModuleList([_DummyBlock(), _DummyBlock()])
        self.lm_head = nn.Linear(128, 64, bias=False)
        # Tie weights just like Qwen2.5-1.5B
        self.lm_head.weight = self.model.embed_tokens.weight


class TestTask1Primitives(unittest.TestCase):
    def test_bit_packing_roundtrip(self):
        torch.manual_seed(6304)
        for bits in (2, 3, 4, 8):
            q = torch.randint(0, 1 << bits, (16, 128), dtype=torch.int32)
            packed = pack_uint_values(q, bits)
            expected_bytes = (q.numel() * bits + 7) // 8
            self.assertEqual(packed.numel(), expected_bytes)
            unpacked = unpack_uint_values(packed, bits, q.numel()).view_as(q)
            self.assertTrue(torch.equal(q, unpacked))

    def test_groupwise_quantization_byte_accounting(self):
        torch.manual_seed(6304)
        w = torch.randn(64, 256, dtype=torch.float16)
        for bits in (2, 3, 4, 8):
            w_hat, info = quantize_matrix_groupwise(w, bits=bits, group_size=128, verify_packing=True)
            self.assertEqual(w_hat.shape, w.shape)
            self.assertEqual(info["pad_cols"], 0)
            self.assertEqual(info["num_groups"], 64 * 2)
            expected_total = compute_projection_packed_bytes(64, 256, bits=bits, extra_fp16_channel_scale=False)
            self.assertEqual(info["total_matrix_bytes"], expected_total)

    def test_tied_weight_accounting(self):
        m = _DummyModel()
        stats = count_model_parameters(m)
        self.assertEqual(stats["num_layers"], 2)
        self.assertEqual(stats["num_eligible_matrices"], 14)
        self.assertEqual(len(stats["tied_parameter_groups"]), 1)
        # embed_tokens counted once: 64*128 = 8192
        self.assertEqual(stats["total_unique_params"], stats["eligible_params"] + stats["excluded_params"])

    def test_nonuniform_exact_zero_matching(self):
        units = [(f"U{i}", 1536 * 1536, float(i)) for i in range(10)]
        target_total = sum(u[1] for u in units) // 2
        sp_map, z_map = compute_nonuniform_sparsity_allocation(
            units, target_sparsity=0.50, lam=0.10, target_total_zeros=target_total
        )
        self.assertEqual(sum(z_map.values()), target_total)
        for sp in sp_map.values():
            self.assertGreaterEqual(sp, 0.10)
            self.assertLessEqual(sp, 0.85)

    def test_p3_block_units_at_clip_bounds_terminate_exactly(self):
        """Regression: block units clipped at s=0.85 / s=0.10 with Qwen2.5-1.5B projection shapes.

        Block-level floor(0.85 * numel) exceeds the sum of per-projection floors by 2, which made the
        projection expansion loop forever (the first Kaggle Task 1 run hung in P3 dev selection).
        """
        class _MetaBlock(nn.Module):
            def __init__(self):
                super().__init__()
                H, KV, I = 1536, 256, 8960
                lin = lambda i, o: nn.Linear(i, o, bias=False, device="meta")
                self.self_attn = nn.Module()
                self.self_attn.q_proj, self.self_attn.k_proj = lin(H, H), lin(H, KV)
                self.self_attn.v_proj, self.self_attn.o_proj = lin(H, KV), lin(H, H)
                self.mlp = nn.Module()
                self.mlp.gate_proj, self.mlp.up_proj, self.mlp.down_proj = lin(H, I), lin(H, I), lin(I, H)

        m = nn.Module()
        m.model = nn.Module()
        m.model.layers = nn.ModuleList([_MetaBlock() for _ in range(6)])
        eligible = enumerate_eligible_projections(m)
        # (sparsity, lambda, block-0 sensitivity, which bound block 0 must hit)
        for sp, lam, s0, side in ((0.75, 0.15, -9.0, 1), (0.50, 0.25, 9.0, 0)):
            sens = [s0, 0, 0, 0, 0, 0]
            target = sum(int(round(sp * info.numel)) for info, _ in eligible)
            units = [(f"L{l:02d}", sum(i.numel for i, _ in eligible if i.layer_idx == l), sens[l]) for l in range(6)]
            bounds = unit_integer_zero_bounds(m, "block", [u[0] for u in units])
            _, zmap = compute_nonuniform_sparsity_allocation(units, sp, lam, target, unit_zero_bounds=bounds)
            self.assertEqual(zmap["L00"], bounds[0][side])   # block 0 is clipped: exercises the bug path
            proj = expand_unit_zeros_to_projections(m, "block", zmap)
            self.assertEqual(sum(proj.values()), target)
            for info, _ in eligible:
                self.assertGreaterEqual(proj[info.key], math.ceil(0.10 * info.numel))
                self.assertLessEqual(proj[info.key], math.floor(0.85 * info.numel))

    def test_q3_milp_respects_budget(self):
        m = _DummyModel()
        stats = count_model_parameters(m)
        # Budget equal to uniform INT4 + extra o_proj scales
        budget = stats["fp16_excluded_bytes"]
        sens = {}
        for l in range(2):
            for p in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                key = f"L{l:02d}.{p}"
                in_f = 256 if p == "down_proj" else 128
                out_f = 256 if p in ("gate_proj", "up_proj") else 128
                budget += compute_projection_packed_bytes(out_f, in_f, 4, extra_fp16_channel_scale=(p == "o_proj"))
                sens[key] = {2: 10.0, 3: 4.0, 4: 1.0, 8: 0.1}
        alloc = solve_q3_milp_allocation(m, sens, target_total_bytes=budget, param_stats=stats)
        self.assertLessEqual(alloc["predicted_total_packed_bytes"], budget)

    def test_sparse_storage_accounting(self):
        m = _DummyModel()
        stats = count_model_parameters(m)
        meta = {
            "per_projection": {
                "p": {"numel": stats["eligible_params"], "actual_nnz": stats["eligible_params"] // 2}
            }
        }
        s_info = compute_sparse_storage_bytes(meta, stats)
        self.assertLess(s_info["total_sparse_bytes"], s_info["dense_fp16_total_bytes"])

    def test_bootstrap_determinism(self):
        wa = [{"nll_sum": 100.0 + i, "scored_tokens": 50} for i in range(20)]
        wb = [{"nll_sum": 105.0 + i, "scored_tokens": 50} for i in range(20)]
        res1 = paired_bootstrap_perplexity_diff(wa, wb, n_resamples=200, seed=6304)
        res2 = paired_bootstrap_perplexity_diff(wa, wb, n_resamples=200, seed=6304)
        self.assertEqual(res1["diff_ppl_ci95"], res2["diff_ppl_ci95"])
        self.assertLess(res1["diff_ppl_point"], 0.0)

        ha = [{"order": i, "raw_correct": 1, "norm_correct": 1} for i in range(30)]
        hb = [{"order": i, "raw_correct": 0, "norm_correct": 0} for i in range(30)]
        hres = paired_bootstrap_hellaswag_diff(ha, hb, n_resamples=200, seed=6304)
        self.assertAlmostEqual(hres["diff_acc_point"], 1.0)


if __name__ == "__main__":
    unittest.main()
