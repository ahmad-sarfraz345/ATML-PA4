"""Task 3 evaluation: sanity checks, prefix banks, bank metrics, answer quality and timed benchmarks."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import torch
import torch.nn.functional as F

from .config import (
    ANSWER_CAPS,
    BANK_MAX_NEW_TOKENS,
    COST_CONTEXT_LENGTHS,
    COST_REPS,
    COST_WARMUP,
    SPEC_BANK_GAMMA,
    SPEED_WARMUP_PROMPTS,
    TEMPERATURE,
    answer_seed,
    bank_seed,
    eval_seed,
)
from .data import chat_prompt_ids, score_math, score_short
from .metrics import (
    group_bank_sources,
    next_token_logprobs_at_positions,
    pairwise_alignment,
    position_bin,
    records_from_sequence,
)
from .spec_decode import (
    measure_step_costs,
    run_toy_chi_square,
    speculative_generate,
    target_only_generate,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_jsonl_gz(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl_gz(path: Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ----------------------------------------------------------------------------------------------
# Sanity / correctness checks
# ----------------------------------------------------------------------------------------------

def check_tokenizers(tok_target, tok_draft, texts: Sequence[str]) -> Dict[str, Any]:
    probes = ["Example 123", "Hello there", "A complicated example with \U0001d70b"]
    plain_ok = all(tok_target.encode(s) == tok_draft.encode(s) for s in probes)
    mismatched = [t[:80] for t in texts if chat_prompt_ids(tok_target, t) != chat_prompt_ids(tok_draft, t)]
    return {
        "n_chat_prompts_checked": len(texts),
        "plain_probe_strings_identical": plain_ok,
        "chat_template_mismatches": mismatched,
        "all_identical": plain_ok and not mismatched,
        "target_vocab_len": len(tok_target),
        "draft_vocab_len": len(tok_draft),
    }


@torch.inference_mode()
def check_split_prefill(model, prompt_ids_list: Sequence[List[int]], device: torch.device, n_extra: int = 8) -> Dict[str, Any]:
    """Full-forward logits vs prefill + incremental decode, and crop-then-refeed consistency."""
    from transformers import DynamicCache

    worst_incr = 0.0
    worst_crop = 0.0
    finite = True
    for ids in prompt_ids_list:
        full_ids = ids + ids[-n_extra:]   # deterministic continuation tokens
        x = torch.tensor([full_ids], dtype=torch.long, device=device)
        full = model(input_ids=x, use_cache=False).logits[0].float()
        finite &= bool(torch.isfinite(full).all())
        split = len(ids)
        cache = DynamicCache()
        model(input_ids=x[:, :split], past_key_values=cache, use_cache=True, logits_to_keep=1)
        incr = []
        for t in range(split, len(full_ids)):
            o = model(input_ids=x[:, t : t + 1], past_key_values=cache, use_cache=True, logits_to_keep=1)
            incr.append(o.logits[0, -1].float())
        incr = torch.stack(incr)
        worst_incr = max(worst_incr, float((incr - full[split:]).abs().max()))
        cache.crop(split + 2)
        o = model(input_ids=x[:, split + 2 :], past_key_values=cache, use_cache=True, logits_to_keep=len(full_ids) - split - 2)
        worst_crop = max(worst_crop, float((o.logits[0].float() - full[split + 2 :]).abs().max()))
    return {"n_prompts": len(prompt_ids_list), "all_logits_finite": finite,
            "max_abs_logit_diff_incremental_vs_full": worst_incr,
            "max_abs_logit_diff_after_crop_refeed": worst_crop}


@torch.inference_mode()
def check_real_sampler(target, draft, prompt_ids: List[int], eos_ids: List[int], device: torch.device) -> Dict[str, Any]:
    """Real-model checks: full acceptance, one-token rounds, EOS and final-token truncation, cache consistency."""
    out: Dict[str, Any] = {}

    # (a) Draft == target -> every proposal accepted and every round ends with a bonus token.
    r = speculative_generate(target, target, prompt_ids, 4, 24, eos_ids, 11, device, ignore_eos=True)
    out["self_draft_all_accepted"] = {
        "accepted": r["accepted"], "proposed": r["proposed"],
        "all_rounds_bonus": all(rd["bonus"] for rd in r["rounds"]),
        "pass": r["accepted"] == r["proposed"] and all(rd["bonus"] for rd in r["rounds"]),
    }
    # (b) One-token generation -> a single gamma_eff = 0 (target-only) round.
    r = speculative_generate(target, draft, prompt_ids, 4, 1, eos_ids, 12, device)
    out["one_token_round"] = {"rounds": r["rounds"], "pass": r["n_output_tokens"] == 1 and r["rounds"][0]["gamma_eff"] == 0}
    # (c) Final-token truncation: never exceed the cap, last rounds use shorter proposals.
    caps_ok = True
    for cap in (5, 7, 10):
        r = speculative_generate(target, draft, prompt_ids, 4, cap, eos_ids, 13 + cap, device, ignore_eos=True)
        caps_ok &= r["n_output_tokens"] == cap
    out["cap_truncation"] = {"pass": caps_ok}
    # (d) EOS handling: declare the 3rd emitted token an EOS id -> output stops right after it.
    base = speculative_generate(target, draft, prompt_ids, 4, 16, eos_ids, 21, device, ignore_eos=True)
    fake_eos = [base["output_ids"][2]]
    first_hit = base["output_ids"].index(fake_eos[0])
    r = speculative_generate(target, draft, prompt_ids, 4, 16, fake_eos, 21, device)
    out["eos_truncation"] = {"expected_len": first_hit + 1, "got_len": r["n_output_tokens"],
                             "stopped_by": r["stopped_by"],
                             "pass": r["n_output_tokens"] == first_hit + 1 and r["stopped_by"] == "eos"}
    # (e) Cache consistency: verification p rows and draft q rows equal uncached forwards.
    worst = {"p": 0.0, "q": 0.0}

    def _hook(info):
        seq = info["committed"] + info["proposals"]
        x = torch.tensor([seq], dtype=torch.long, device=device)
        g = len(info["proposals"])
        n0 = len(info["committed"])
        ref_p = F.softmax(target(input_ids=x, use_cache=False).logits[0, n0 - 1 : n0 + g].float() / TEMPERATURE, -1)
        worst["p"] = max(worst["p"], float((ref_p - info["p"]).abs().max()))
        if g > 0:
            ref_q = F.softmax(draft(input_ids=x, use_cache=False).logits[0, n0 - 1 : n0 + g - 1].float() / TEMPERATURE, -1)
            worst["q"] = max(worst["q"], float((ref_q - info["q"]).abs().max()))

    r = speculative_generate(target, draft, prompt_ids, 4, 32, eos_ids, 31, device, ignore_eos=True, debug_hook=_hook)
    out["cache_consistency"] = {"rounds": r["n_rounds"], "max_abs_prob_diff_target": worst["p"],
                                "max_abs_prob_diff_draft": worst["q"],
                                "pass": worst["p"] < 1e-2 and worst["q"] < 1e-2}
    out["all_pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict) and "pass" in v)
    return out


def run_toy_checks(n_samples: int = 100_000) -> Dict[str, Any]:
    exact = run_toy_chi_square(n_samples=n_samples, residual_mode="exact")
    buggy = run_toy_chi_square(n_samples=n_samples, residual_mode="buggy_p")
    return {
        "exact_sampler": exact,
        "negative_control_residual_replaced_by_p": buggy,
        "pass": (not exact["rejected_at_0.01"]) and buggy["rejected_at_0.01"] and exact["min_expected_count"] >= 10,
    }


# ----------------------------------------------------------------------------------------------
# Prefix banks
# ----------------------------------------------------------------------------------------------

def generate_bank(
    bank: str,
    prompts: Sequence[Dict[str, Any]],
    tokenizer,
    sample_fn: Callable[[List[int], int], Dict[str, Any]],
    producing_checkpoint: str,
) -> Dict[str, Any]:
    """Sample one response (<=192 tokens) per test prompt and save stratified prefix records."""
    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    lengths = []
    for j, p in enumerate(prompts):
        ids = chat_prompt_ids(tokenizer, p["prompt"])
        seed = bank_seed(bank, j)
        r = sample_fn(ids, seed)
        seq = r["output_ids"]
        lengths.append(len(seq))
        records.extend(
            records_from_sequence(
                p["id"], p["domain"], bank, p["prompt"], seq,
                extra={"source_generation_seed": seed, "workload": p["workload"],
                       "producing_checkpoint": producing_checkpoint, "stopped_by": r["stopped_by"]},
            )
        )
        if (j + 1) % 40 == 0:
            print(f"[bank {bank}] {j + 1}/{len(prompts)}", flush=True)
    return {"bank": bank, "records": records, "source_lengths": lengths, "generation_s": time.perf_counter() - t0}


def bank_sampler_target_only(model, eos_ids, device):
    return lambda ids, seed: target_only_generate(model, ids, BANK_MAX_NEW_TOKENS, eos_ids, seed, device, TEMPERATURE)


def bank_sampler_speculative(target, draft, eos_ids, device):
    return lambda ids, seed: speculative_generate(target, draft, ids, SPEC_BANK_GAMMA, BANK_MAX_NEW_TOKENS,
                                                  eos_ids, seed, device, TEMPERATURE)


@torch.inference_mode()
def compute_bank_metrics(
    target,
    drafts: Dict[str, Any],
    tokenizer,
    records: Sequence[Dict[str, Any]],
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Per saved prefix position: alignment metrics of every draft against the target."""
    groups = group_bank_sources(records)
    workload_of = {(r["bank"], r["prompt_id"]): r.get("workload") for r in records}
    rows: List[Dict[str, Any]] = []
    for n, ((bank, pid), g) in enumerate(sorted(groups.items())):
        p_ids = chat_prompt_ids(tokenizer, g["prompt"])
        positions = g["positions"]
        wl = workload_of[(bank, pid)]
        logp_t = next_token_logprobs_at_positions(target, p_ids, g["longest"], positions, device)
        t_top = logp_t.argmax(-1).tolist()
        for name, model in drafts.items():
            logq = next_token_logprobs_at_positions(model, p_ids, g["longest"], positions, device)
            met = pairwise_alignment(logp_t, logq)
            d_top = logq.argmax(-1).tolist()
            for i, pos in enumerate(positions):
                rows.append({
                    "bank": bank, "prompt_id": pid, "domain": g["domain"], "workload": wl, "draft": name,
                    "position": pos, "position_bin": position_bin(pos),
                    "forward_kl": float(met["forward_kl"][i]), "reverse_kl": float(met["reverse_kl"][i]),
                    "tv": float(met["tv"][i]), "greedy_agree": float(met["greedy_agree"][i]),
                    "expected_accept": float(met["expected_accept"][i]),
                    "target_top1": t_top[i], "draft_top1": d_top[i],
                })
        if (n + 1) % 100 == 0:
            print(f"[bank metrics] {n + 1}/{len(groups)} sources", flush=True)
    return rows


# ----------------------------------------------------------------------------------------------
# Standalone answer quality
# ----------------------------------------------------------------------------------------------

def evaluate_answer_quality(
    model, name: str, tokenizer, prompts: Sequence[Dict[str, Any]], eos_ids, device: torch.device, reps: Sequence[int]
) -> List[Dict[str, Any]]:
    rows = []
    for rep in reps:
        for p in prompts:
            ids = chat_prompt_ids(tokenizer, p["prompt"])
            cap = ANSWER_CAPS[p["domain"]]
            r = target_only_generate(model, ids, cap, eos_ids, answer_seed(p["index"], rep), device, TEMPERATURE)
            text = tokenizer.decode(r["output_ids"], skip_special_tokens=True)
            sc = score_math(text, p["gold"]) if p["domain"] == "math" else score_short(text, p["gold"])
            rows.append({"model": name, "rep": rep, "prompt_id": p["id"], "workload": p["workload"],
                         "gold": p["gold"], "n_tokens": r["n_output_tokens"], "stopped_by": r["stopped_by"],
                         "truncated": int(r["stopped_by"] == "length"), "text": text, **sc})
        print(f"[answer quality] {name} rep {rep} done", flush=True)
    return rows


# ----------------------------------------------------------------------------------------------
# Timed speculative benchmarks (run with nothing else on the machine's GPUs)
# ----------------------------------------------------------------------------------------------

def _strip(res: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: v for k, v in res.items() if k not in ("rounds",)}
    out["round_gammas"] = [r["gamma_eff"] for r in res.get("rounds", [])]
    out["round_accepted"] = [r["n_accepted"] for r in res.get("rounds", [])]
    return out


def _measured(fn, device: torch.device) -> Dict[str, Any]:
    if device.type == "cuda":
        _sync(device)
        torch.cuda.reset_peak_memory_stats(device)
        base_alloc = int(torch.cuda.memory_allocated(device))
    res = fn()
    if device.type == "cuda":
        res["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
        res["resident_allocated_before_bytes"] = base_alloc
    return res


def run_speed_benchmark(
    target,
    drafts: Dict[str, Any],
    tokenizer,
    prompts: Sequence[Dict[str, Any]],
    eos_ids,
    device: torch.device,
    gammas: Sequence[int],
    reps: Sequence[int],
    max_new_tokens: int,
    ignore_eos: bool,
    label: str,
) -> Dict[str, Any]:
    """Every (draft, gamma) condition with an adjacent paired target-only run, counterbalanced.

    Condition order is rotated per (prompt, rep) and the spec/target-only order alternates, so no
    draft or method is systematically measured first.
    """
    conds = [(d, g) for d in drafts for g in gammas]
    rows: List[Dict[str, Any]] = []
    prompt_ids = {p["id"]: chat_prompt_ids(tokenizer, p["prompt"]) for p in prompts}

    # Warm-up: each condition on a few prompts (not recorded) after measuring one cold run.
    t0 = time.perf_counter()
    cold = {}
    for d, g in conds:
        ids = prompt_ids[prompts[0]["id"]]
        tc = time.perf_counter()
        speculative_generate(target, drafts[d], ids, g, max_new_tokens, eos_ids, 1, device, ignore_eos=ignore_eos)
        _sync(device)
        cold[f"{d}_g{g}"] = time.perf_counter() - tc
        for p in prompts[1 : 1 + SPEED_WARMUP_PROMPTS]:
            speculative_generate(target, drafts[d], prompt_ids[p["id"]], g, max_new_tokens, eos_ids, 2, device,
                                 ignore_eos=ignore_eos)
    for p in prompts[:SPEED_WARMUP_PROMPTS]:
        target_only_generate(target, prompt_ids[p["id"]], max_new_tokens, eos_ids, 3, device, ignore_eos=ignore_eos)
    warm_s = time.perf_counter() - t0

    n_done = 0
    for rep in reps:
        for pi, p in enumerate(prompts):
            ids = prompt_ids[p["id"]]
            seed = eval_seed(p["index"], rep)
            k = (pi + rep) % len(conds)
            order = conds[k:] + conds[:k]
            for ci, (d, g) in enumerate(order):
                spec_first = (pi + rep + ci) % 2 == 0

                def _spec():
                    return speculative_generate(target, drafts[d], ids, g, max_new_tokens, eos_ids, seed, device,
                                                TEMPERATURE, ignore_eos=ignore_eos, timing=True)

                def _tgt():
                    return target_only_generate(target, ids, max_new_tokens, eos_ids, seed, device, TEMPERATURE,
                                                ignore_eos=ignore_eos, timing=True)

                if spec_first:
                    s = _measured(_spec, device)
                    t = _measured(_tgt, device)
                else:
                    t = _measured(_tgt, device)
                    s = _measured(_spec, device)
                ratio = None
                if s.get("end_to_end_tokens_per_s") and t.get("end_to_end_tokens_per_s"):
                    ratio = s["end_to_end_tokens_per_s"] / t["end_to_end_tokens_per_s"]
                rows.append({
                    "label": label, "rep": rep, "prompt_id": p["id"], "prompt_index": p["index"],
                    "workload": p["workload"], "prompt_len": len(ids), "draft": d, "gamma": g, "seed": seed,
                    "spec_first": spec_first, "spec": _strip(s), "target_only": _strip(t),
                    "throughput_ratio_spec_over_target": ratio,
                })
            n_done += 1
            if n_done % 20 == 0:
                print(f"[{label}] {n_done}/{len(prompts) * len(reps)} prompt-reps", flush=True)
    return {"label": label, "conditions": [f"{d}_g{g}" for d, g in conds], "cold_first_run_s": cold,
            "warmup_total_s": warm_s, "rows": rows}


def run_unmerged_timing(
    target, merged, unmerged, tokenizer, prompts, eos_ids, device: torch.device, gammas: Sequence[int],
    max_new_tokens: int,
) -> List[Dict[str, Any]]:
    """Merged vs unmerged (PEFT wrapper) draft, adjacent and counterbalanced, rep-0 seeds."""
    rows = []
    for pi, p in enumerate(prompts[:SPEED_WARMUP_PROMPTS]):
        ids = chat_prompt_ids(tokenizer, p["prompt"])
        for g in gammas:
            speculative_generate(target, unmerged, ids, g, max_new_tokens, eos_ids, 4, device)
    for pi, p in enumerate(prompts):
        ids = chat_prompt_ids(tokenizer, p["prompt"])
        seed = eval_seed(p["index"], 0)
        for g in gammas:
            pair = {}
            order = ("merged", "unmerged") if (pi + g) % 2 == 0 else ("unmerged", "merged")
            for which in order:
                dm = merged if which == "merged" else unmerged
                pair[which] = _strip(_measured(
                    lambda: speculative_generate(target, dm, ids, g, max_new_tokens, eos_ids, seed, device,
                                                 TEMPERATURE, timing=True), device))
            rows.append({"prompt_id": p["id"], "workload": p["workload"], "gamma": g, "order": list(order), **pair})
    return rows


def run_step_costs(target, drafts: Dict[str, Any], tokenizer, prompts, device: torch.device, gammas) -> List[Dict[str, Any]]:
    """Isolated draft/target single-step and verification costs at fixed context lengths built from real prompts."""
    stream: List[int] = []
    for p in prompts:
        if p["domain"] == "math":
            stream.extend(chat_prompt_ids(tokenizer, p["prompt"]))
        if len(stream) >= max(COST_CONTEXT_LENGTHS):
            break
    rows = []
    for L in COST_CONTEXT_LENGTHS:
        ctx = stream[:L]
        for name, d in drafts.items():
            r = measure_step_costs(target, d, ctx, gammas, device, warmup=COST_WARMUP, reps=COST_REPS)
            r["draft"] = name
            rows.append(r)
    return rows
