"""Evaluation suites (perplexity, HellaSwag, latency/VRAM, qualitative cases) for Task 1."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DECODE_STEPS, PREFILL_LENGTHS, TIMING_REPS, TIMING_WARMUP_REPS
from .data import HELLASWAG_PROMPT_FORMAT


@torch.inference_mode()
def evaluate_perplexity(
    model: nn.Module,
    windows: List[Dict[str, Any]],
    device: str = "cuda:0",
    batch_size: int = 8,
    save_per_window: bool = True,
) -> Dict[str, Any]:
    """Evaluate exact token NLL and perplexity over fixed nonoverlapping windows."""
    dev = torch.device(device)
    # Group windows by exact token length so zero padding is ever needed
    by_len: Dict[int, List[Tuple[int, Dict[str, Any]]]] = {}
    for idx, w in enumerate(windows):
        L = len(w["token_ids"])
        by_len.setdefault(L, []).append((idx, w))

    per_window_nll = [0.0] * len(windows)
    per_window_tok = [int(w["scored_tokens"]) for w in windows]

    for length, items in by_len.items():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            ids = torch.tensor([w["token_ids"] for _, w in chunk], dtype=torch.long, device=dev)
            logits = model(input_ids=ids, use_cache=False).logits
            shift_logits = logits[:, :-1, :].float()
            shift_labels = ids[:, 1:]
            token_nll = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                reduction="none",
            ).view(len(chunk), length - 1)

            for b_i, (orig_idx, w) in enumerate(chunk):
                lo, hi = w["score_target_offsets"]
                # token_nll index k predicts token at position k + 1
                nll_sum = float(token_nll[b_i, lo - 1 : hi - 1].sum().item())
                per_window_nll[orig_idx] = nll_sum

    total_nll = float(sum(per_window_nll))
    total_tokens = int(sum(per_window_tok))
    mean_nll = total_nll / total_tokens
    ppl = math.exp(mean_nll)

    result: Dict[str, Any] = {
        "num_windows": len(windows),
        "n_scored_tokens": total_tokens,
        "total_nll": total_nll,
        "mean_nll": mean_nll,
        "perplexity": ppl,
    }
    if save_per_window:
        result["per_window"] = [
            {
                "window_idx": i,
                "source_row": int(w["source_row"]),
                "token_offset": int(w["token_offset"]),
                "scored_tokens": per_window_tok[i],
                "nll_sum": per_window_nll[i],
            }
            for i, w in enumerate(windows)
        ]
    return result


@torch.inference_mode()
def evaluate_dev_perplexity(
    model: nn.Module,
    dev_sequences: List[List[int]],
    device: str = "cuda:0",
    batch_size: int = 8,
) -> Dict[str, float]:
    """Evaluate perplexity on the 32-sequence C4 development manifest."""
    windows = [
        {
            "source_row": i,
            "token_offset": 0,
            "token_ids": seq,
            "score_target_offsets": [1, len(seq)],
            "scored_tokens": len(seq) - 1,
        }
        for i, seq in enumerate(dev_sequences)
    ]
    res = evaluate_perplexity(model, windows, device=device, batch_size=batch_size, save_per_window=False)
    return {
        "n_scored_tokens": res["n_scored_tokens"],
        "mean_nll": res["mean_nll"],
        "perplexity": res["perplexity"],
    }


def _longest_common_prefix_len(a: List[int], b: List[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


@torch.inference_mode()
def evaluate_hellaswag(
    model: nn.Module,
    examples: List[Dict[str, Any]],
    tokenizer,
    device: str = "cuda:0",
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Zero-shot HellaSwag evaluation returning raw accuracy, acc_norm, and per-example scores."""
    dev = torch.device(device)
    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    flat_inputs: List[List[int]] = []
    flat_cont_start: List[int] = []
    flat_char_len: List[int] = []
    bpe_boundary_fallbacks = 0

    for ex in examples:
        ctx_ids = tokenizer.encode(ex["query"], add_special_tokens=False)
        for choice in ex["choices"]:
            full_ids = tokenizer.encode(f"{ex['query']} {choice}", add_special_tokens=False)
            if len(full_ids) > len(ctx_ids) and full_ids[: len(ctx_ids)] == ctx_ids:
                cont_start = len(ctx_ids)
            else:
                cont_start = _longest_common_prefix_len(ctx_ids, full_ids)
                bpe_boundary_fallbacks += 1
            flat_inputs.append(full_ids)
            flat_cont_start.append(cont_start)
            flat_char_len.append(max(len(choice), 1))

    # Evaluate in batches of sequences
    flat_logprob_sums: List[float] = [0.0] * len(flat_inputs)
    flat_tok_lens: List[int] = [len(ids) - s for ids, s in zip(flat_inputs, flat_cont_start)]

    # Sort indices by length to minimize padding overhead, then map back
    order = sorted(range(len(flat_inputs)), key=lambda i: len(flat_inputs[i]))
    for start in range(0, len(order), batch_size):
        batch_indices = order[start : start + batch_size]
        max_len = max(len(flat_inputs[i]) for i in batch_indices)
        input_tensor = torch.full((len(batch_indices), max_len), pad_id, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((len(batch_indices), max_len), dtype=torch.long, device=dev)
        for r_i, idx in enumerate(batch_indices):
            seq = flat_inputs[idx]
            input_tensor[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
            attn_mask[r_i, : len(seq)] = 1

        logits = model(input_ids=input_tensor, attention_mask=attn_mask, use_cache=False).logits
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        targets = input_tensor[:, 1:]
        tok_lps = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

        for r_i, idx in enumerate(batch_indices):
            c_start = flat_cont_start[idx]
            c_end = len(flat_inputs[idx])
            if c_end > c_start:
                # Target token at position p corresponds to tok_lps index p - 1
                lp_sum = float(tok_lps[r_i, max(c_start - 1, 0) : c_end - 1].sum().item())
            else:
                lp_sum = -1e9
            flat_logprob_sums[idx] = lp_sum

    per_example: List[Dict[str, Any]] = []
    raw_correct = 0
    norm_correct = 0
    for ex_i, ex in enumerate(examples):
        base = 4 * ex_i
        lps = flat_logprob_sums[base : base + 4]
        clens = flat_char_len[base : base + 4]
        tlens = flat_tok_lens[base : base + 4]
        norm_scores = [lp / cl for lp, cl in zip(lps, clens)]
        pred_raw = int(np.argmax(lps))
        pred_norm = int(np.argmax(norm_scores))
        gold = int(ex["gold_label"])
        raw_correct += int(pred_raw == gold)
        norm_correct += int(pred_norm == gold)
        per_example.append(
            {
                "order": ex["order"],
                "source_row_index": ex["source_row_index"],
                "gold_label": gold,
                "pred_raw": pred_raw,
                "pred_norm": pred_norm,
                "raw_correct": int(pred_raw == gold),
                "norm_correct": int(pred_norm == gold),
                "logprob_sums": lps,
                "norm_scores": norm_scores,
                "char_lengths": clens,
                "token_lengths": tlens,
            }
        )

    n = len(examples)
    return {
        "num_examples": n,
        "prompt_format": HELLASWAG_PROMPT_FORMAT,
        "bpe_boundary_fallbacks": bpe_boundary_fallbacks,
        "acc": raw_correct / n,
        "acc_norm": norm_correct / n,
        "raw_correct": raw_correct,
        "norm_correct": norm_correct,
        "per_example": per_example,
    }


@torch.inference_mode()
def benchmark_resources(
    model: nn.Module,
    seed_tokens: List[int],
    device: str = "cuda:0",
    warmup_reps: int = TIMING_WARMUP_REPS,
    timed_reps: int = TIMING_REPS,
) -> Dict[str, Any]:
    """Measure CUDA-synchronized prefill (512, 2048), 64-token decode latency, and peak VRAM."""
    dev = torch.device(device)
    # Build deterministic fixed-length prompt tensors from calibration token stream
    tiled = (seed_tokens * ((2048 // len(seed_tokens)) + 2))[:2048]
    prompt_512 = torch.tensor(tiled[:512], dtype=torch.long, device=dev).unsqueeze(0)
    prompt_2048 = torch.tensor(tiled[:2048], dtype=torch.long, device=dev).unsqueeze(0)

    def _time_fn(fn) -> Tuple[List[float], int, int]:
        for _ in range(warmup_reps):
            fn()
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        times_ms: List[float] = []
        for _ in range(timed_reps):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
        peak_alloc = int(torch.cuda.max_memory_allocated(dev))
        peak_res = int(torch.cuda.max_memory_reserved(dev))
        return times_ms, peak_alloc, peak_res

    def _prefill_512():
        _ = model(input_ids=prompt_512, use_cache=True)

    def _prefill_2048():
        _ = model(input_ids=prompt_2048, use_cache=True)

    p512_ms, p512_alloc, p512_res = _time_fn(_prefill_512)
    p2048_ms, p2048_alloc, p2048_res = _time_fn(_prefill_2048)

    # 64-token decode from a 512-token prefill
    for _ in range(warmup_reps):
        out = model(input_ids=prompt_512, use_cache=True)
        past = out.past_key_values
        next_tok = torch.argmax(out.logits[:, -1:, :], dim=-1)
        for _ in range(DECODE_STEPS):
            step_out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
            past = step_out.past_key_values
            next_tok = torch.argmax(step_out.logits[:, -1:, :], dim=-1)

    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    decode_ms: List[float] = []
    for _ in range(timed_reps):
        pre_out = model(input_ids=prompt_512, use_cache=True)
        past = pre_out.past_key_values
        next_tok = torch.argmax(pre_out.logits[:, -1:, :], dim=-1)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(DECODE_STEPS):
            step_out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
            past = step_out.past_key_values
            next_tok = torch.argmax(step_out.logits[:, -1:, :], dim=-1)
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        decode_ms.append((t1 - t0) * 1000.0)
    dec_alloc = int(torch.cuda.max_memory_allocated(dev))
    dec_res = int(torch.cuda.max_memory_reserved(dev))

    def _summarize(vals: List[float], tokens: int) -> Dict[str, Any]:
        arr = np.array(vals, dtype=np.float64)
        mean_ms = float(arr.mean())
        return {
            "reps": len(vals),
            "warmup_reps": warmup_reps,
            "mean_ms": mean_ms,
            "std_ms": float(arr.std(ddof=1)) if len(vals) > 1 else 0.0,
            "median_ms": float(np.median(arr)),
            "tokens_per_sec": float(tokens / (mean_ms / 1000.0)),
            "all_ms": [float(x) for x in vals],
        }

    return {
        "execution_mode": "dense_fp16_cuda",
        "prefill_512": _summarize(p512_ms, 512),
        "prefill_2048": _summarize(p2048_ms, 2048),
        "decode_64": _summarize(decode_ms, DECODE_STEPS),
        "peak_allocated_bytes": max(p512_alloc, p2048_alloc, dec_alloc),
        "peak_reserved_bytes": max(p512_res, p2048_res, dec_res),
        "peak_allocated_by_op_bytes": {
            "prefill_512": p512_alloc,
            "prefill_2048": p2048_alloc,
            "decode_64": dec_alloc,
        },
    }


@torch.inference_mode()
def generate_qualitative_continuations(
    model: nn.Module,
    tokenizer,
    dev_sequences: List[List[int]],
    prompt_indices: Tuple[int, ...] = (0, 1, 2, 3),
    prefix_tokens: int = 48,
    max_new_tokens: int = 48,
    device: str = "cuda:0",
) -> List[Dict[str, Any]]:
    """Generate deterministic greedy continuations on fixed C4 dev prefixes."""
    dev = torch.device(device)
    cases = []
    for idx in prompt_indices:
        p_ids = dev_sequences[idx][:prefix_tokens]
        inp = torch.tensor(p_ids, dtype=torch.long, device=dev).unsqueeze(0)
        out_ids = model.generate(
            inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )[0].tolist()
        gen_ids = out_ids[len(p_ids) :]
        cases.append(
            {
                "dev_seq_idx": idx,
                "prompt_text": tokenizer.decode(p_ids, skip_special_tokens=True),
                "generated_text": tokenizer.decode(gen_ids, skip_special_tokens=True),
                "generated_token_ids": gen_ids,
            }
        )
    return cases
