"""Unit tests for Task 3: exact speculative sampling, cache rollback, distillation pieces and scoring."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from src.task3 import distill as distill_mod
from src.task3 import data as data_mod
from src.task3.data import QuotaSchedule, extract_math_answer, score_math, score_short
from src.task3.metrics import bank_sampling_positions, group_bank_sources, pairwise_alignment, records_from_sequence
from src.task3.spec_decode import (
    break_even_alpha,
    predicted_speedup,
    run_toy_chi_square,
    speculative_generate,
    target_only_generate,
    verify_proposals,
)


def _tiny_qwen(seed: int, vocab: int = 7):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    m = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():   # sharpen logits so target and draft differ substantially
        m.lm_head.weight.mul_(8.0)
    return m


class TestAcceptReject(unittest.TestCase):
    def test_identical_distributions_always_accept_and_bonus(self):
        g = torch.Generator().manual_seed(0)
        p = torch.softmax(torch.randn(4, 5), -1)
        for _ in range(200):
            props = torch.multinomial(p[:3], 1, generator=g).squeeze(1)
            n_acc, _, bonus = verify_proposals(p, p[:3].clone(), props, g)
            self.assertEqual(n_acc, 3)
            self.assertTrue(bonus)

    def test_residual_never_samples_overproposed_token(self):
        g = torch.Generator().manual_seed(1)
        p = torch.tensor([[0.0, 0.5, 0.5], [0.2, 0.3, 0.5]])
        q = torch.tensor([[1.0, 0.0, 0.0]])
        for _ in range(200):
            n_acc, nxt, bonus = verify_proposals(p, q, torch.tensor([0]), g)
            self.assertEqual(n_acc, 0)     # p(0) = 0 -> always rejected
            self.assertFalse(bonus)
            self.assertNotEqual(nxt, 0)    # residual [p - q]_+ has no mass on token 0

    def test_toy_markov_exact_passes_and_negative_control_fails(self):
        exact = run_toy_chi_square(n_samples=20_000, residual_mode="exact", seed=6304)
        buggy = run_toy_chi_square(n_samples=20_000, residual_mode="buggy_p", seed=6304)
        self.assertGreaterEqual(exact["min_expected_count"], 10)
        self.assertGreater(exact["p_value"], 0.01)
        self.assertLess(buggy["p_value"], 0.01)
        self.assertGreater(exact["n_fully_accepted_bonus_rounds"], 0)
        self.assertGreater(exact["n_one_token_target_only_rounds"], 0)

    def test_cost_model(self):
        self.assertAlmostEqual(predicted_speedup(0.0, 4, 0.1, 1.0), 1.0 / 1.4)
        self.assertIsNone(break_even_alpha(2, 1.0, 2.0))       # 1 + a + a^2 <= 3 = gamma*c + v for all a
        be = break_even_alpha(2, 0.1, 1.0)                      # need 1 + a + a^2 > 1.2
        self.assertTrue(0.15 < be < 0.2)


class TestRealDecoderOnTinyModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = _tiny_qwen(1)
        cls.draft = _tiny_qwen(2)
        cls.dev = torch.device("cpu")
        cls.prompt = [1, 2, 3, 4]

    def test_cache_rollback_matches_uncached_forward(self):
        worst = {"p": 0.0, "q": 0.0}

        def hook(info):
            seq = info["committed"] + info["proposals"]
            n0, g = len(info["committed"]), len(info["proposals"])
            x = torch.tensor([seq])
            ref_p = F.softmax(self.target(input_ids=x).logits[0, n0 - 1 : n0 + g].float(), -1)
            worst["p"] = max(worst["p"], float((ref_p - info["p"]).abs().max()))
            if g:
                ref_q = F.softmax(self.draft(input_ids=x).logits[0, n0 - 1 : n0 + g - 1].float(), -1)
                worst["q"] = max(worst["q"], float((ref_q - info["q"]).abs().max()))

        for seed in range(5):
            r = speculative_generate(self.target, self.draft, self.prompt, 3, 20, [], seed, self.dev,
                                     ignore_eos=True, debug_hook=hook)
            self.assertEqual(r["n_output_tokens"], 20)
        self.assertLess(worst["p"], 1e-5)
        self.assertLess(worst["q"], 1e-5)

    def test_self_draft_fully_accepts(self):
        r = speculative_generate(self.target, self.target, self.prompt, 4, 15, [], 3, self.dev, ignore_eos=True)
        self.assertEqual(r["accepted"], r["proposed"])
        self.assertTrue(all(rd["bonus"] for rd in r["rounds"]))

    def test_cap_one_token_and_eos(self):
        for cap in (1, 2, 5, 9):
            r = speculative_generate(self.target, self.draft, self.prompt, 4, cap, [], 5, self.dev, ignore_eos=True)
            self.assertEqual(r["n_output_tokens"], cap)
        r = speculative_generate(self.target, self.draft, self.prompt, 4, 1, [], 5, self.dev)
        self.assertEqual(r["rounds"][0]["gamma_eff"], 0)
        base = speculative_generate(self.target, self.draft, self.prompt, 4, 12, [], 8, self.dev, ignore_eos=True)
        eos = base["output_ids"][3]
        r = speculative_generate(self.target, self.draft, self.prompt, 4, 12, [eos], 8, self.dev)
        self.assertEqual(r["output_ids"], base["output_ids"][: base["output_ids"].index(eos) + 1])
        self.assertEqual(r["stopped_by"], "eos")
        t = target_only_generate(self.target, self.prompt, 6, [], 2, self.dev, ignore_eos=True)
        self.assertEqual(t["n_output_tokens"], 6)

    def test_real_model_joint_distribution_chi_square(self):
        """Speculative output law equals the tiny target's exact 2-token joint law."""
        from scipy.stats import chisquare

        vocab = 3
        tgt, drf = _tiny_qwen(11, vocab), _tiny_qwen(12, vocab)
        prompt = [0, 1]
        with torch.no_grad():
            p1 = F.softmax(tgt(input_ids=torch.tensor([prompt])).logits[0, -1], -1)
            joint = {}
            for a in range(vocab):
                p2 = F.softmax(tgt(input_ids=torch.tensor([prompt + [a]])).logits[0, -1], -1)
                for b in range(vocab):
                    joint[(a, b)] = float(p1[a] * p2[b])
        n = 3000
        counts = {k: 0 for k in joint}
        for s in range(n):
            r = speculative_generate(tgt, drf, prompt, 2, 2, [], 1000 + s, self.dev, ignore_eos=True)
            counts[tuple(r["output_ids"])] += 1
        keys = [k for k in joint if joint[k] * n >= 5]
        obs = [counts[k] for k in keys]
        exp = [joint[k] * n for k in keys]
        scale = sum(obs) / sum(exp)
        self.assertGreater(chisquare(obs, [e * scale for e in exp]).pvalue, 0.001)


class TestDistillationPieces(unittest.TestCase):
    def test_forward_kl_matches_manual(self):
        t = torch.log_softmax(torch.randn(5, 11), -1)
        s = torch.randn(5, 11)
        ref = sum(F.kl_div(torch.log_softmax(s[i], -1), t[i], log_target=True, reduction="sum") for i in range(5))
        self.assertAlmostEqual(float(distill_mod.forward_kl_sum(t, s)), float(ref), places=4)

    def test_schedule_proportional_and_round_robin(self):
        prompts = {"math": [{"id": f"m{i}", "prompt": "x"} for i in range(5)],
                   "short": [{"id": f"s{i}", "prompt": "y"} for i in range(3)]}
        sch = QuotaSchedule(prompts, quotas={"math": 30, "short": 10})
        seen = []
        while not sch.done():
            c = sch.next_category()
            pr = sch.next_prompt(c)
            seen.append((c, pr["id"]))
            sch.consume(c, 4 if c == "math" else 2)
        self.assertEqual(sch.used, {"math": 30, "short": 10})
        math_ids = [i for c, i in seen if c == "math"]
        self.assertEqual(sorted(math_ids[:5]), [f"m{i}" for i in range(5)])   # full pass before reuse
        self.assertEqual(len(math_ids), 8)                                     # ceil(30 / 4) presentations
        self.assertEqual(math_ids[5:8], math_ids[:3])                          # same permutation reused

    def test_training_splits_updates_at_256_boundary(self):
        """Tiny teacher/student with the real Qwen vocabulary size is too heavy; use a stub tokenizer."""
        teacher = _tiny_qwen(21, vocab=50)
        student_base = _tiny_qwen(22, vocab=50)

        class Tok:
            def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True):
                return [1, 2, 3, len(msgs[0]["content"]) % 40 + 5]

        prompts = {"math": [{"id": f"m{i}", "prompt": "q" * i} for i in range(6)],
                   "short": [{"id": f"s{i}", "prompt": "s" * i} for i in range(4)]}
        old = (dict(data_mod.QUOTA_TOKENS), dict(distill_mod.QUOTA_TOKENS), distill_mod.TOKENS_PER_UPDATE,
               dict(distill_mod.RESPONSE_CAPS))
        try:
            for d in (data_mod.QUOTA_TOKENS, distill_mod.QUOTA_TOKENS):
                d.clear()
                d.update({"math": 70, "short": 23})
            distill_mod.TOKENS_PER_UPDATE = 16
            distill_mod.RESPONSE_CAPS.update({"math": 12, "short": 5})
            import tempfile
            from pathlib import Path

            with tempfile.TemporaryDirectory() as td:
                res = distill_mod.train_student("on_policy", 6304, teacher, student_base, Tok(), prompts, [],
                                                torch.device("cpu"), Path(td))
        finally:
            for d, o in ((data_mod.QUOTA_TOKENS, old[0]), (distill_mod.QUOTA_TOKENS, old[1])):
                d.clear()
                d.update(o)
            distill_mod.TOKENS_PER_UPDATE = old[2]
            distill_mod.RESPONSE_CAPS.clear()
            distill_mod.RESPONSE_CAPS.update(old[3])
        self.assertEqual(res["teacher_scored_tokens"], 93)
        self.assertEqual(res["math_tokens"], 70)
        self.assertEqual(res["short_tokens"], 23)
        sizes = [u["tokens_in_update"] for u in res["updates"]]
        self.assertEqual(sizes, [16] * 5 + [13])
        self.assertGreater(res["adapter_trainable_params"], 0)


class TestScoringAndBanks(unittest.TestCase):
    def test_math_extraction(self):
        self.assertEqual(extract_math_answer("so \\boxed{1,234} done 7")["value"], 1234.0)
        self.assertEqual(extract_math_answer("answer is 42.")["source"], "last_number")
        self.assertEqual(score_math("The total is $18.", "18")["correct"], 1)
        self.assertEqual(score_math("no digits", "18")["unextractable"], 1)

    def test_short_scoring(self):
        self.assertEqual(score_short("October.", "October"), {"correct": 1, "format_compliant": 1})
        self.assertEqual(score_short("The month is october", "October"), {"correct": 1, "format_compliant": 0})
        self.assertEqual(score_short("DEX", "DE")["correct"], 0)

    def test_bank_positions_and_grouping(self):
        seq = list(range(100, 300))
        recs = records_from_sequence("GSM8K-0000", "math", "teacher", "q", seq)
        pos = [r["position"] for r in recs]
        self.assertEqual(len(pos), 48)
        self.assertEqual(pos, bank_sampling_positions("GSM8K-0000", "teacher", len(seq)))
        g = group_bank_sources(recs)[("teacher", "GSM8K-0000")]
        self.assertEqual(g["longest"], seq[: max(pos) - 1])
        short = records_from_sequence("S", "short", "teacher", "q", [5, 6, 7])
        self.assertEqual(sorted(r["position"] for r in short), [1, 2, 3])

    def test_alignment_metrics(self):
        lp = torch.log_softmax(torch.randn(3, 9), -1)
        m = pairwise_alignment(lp, lp)
        self.assertTrue((abs(m["tv"]) < 1e-6).all())
        self.assertTrue((abs(m["expected_accept"] - 1) < 1e-6).all())
        self.assertTrue((m["greedy_agree"] == 1).all())


if __name__ == "__main__":
    unittest.main()
