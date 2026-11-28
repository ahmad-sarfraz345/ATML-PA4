"""Distribution-alignment metrics on common prefix banks and paired bootstrap utilities for Task 3."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

POSITION_BINS: Tuple[Tuple[int, int], ...] = ((1, 16), (17, 32), (33, 64), (65, 192))


def position_bin(pos: int) -> str:
    for lo, hi in POSITION_BINS:
        if lo <= pos <= hi:
            return f"[{lo},{hi}]"
    return "other"


def group_bank_sources(records: Iterable[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Group bank records by (bank, prompt_id); reconstruct the longest saved response prefix.

    Every record of one (bank, prompt_id) is a prefix of the same sampled source response, so one
    forward pass over the longest prefix yields the next-token distribution at every saved position.
    """
    groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in records:
        key = (r["bank"], r["prompt_id"])
        g = groups.setdefault(
            key, {"bank": r["bank"], "prompt_id": r["prompt_id"], "domain": r.get("domain"),
                  "prompt": r["prompt"], "positions": [], "longest": []}
        )
        g["positions"].append(int(r["position"]))
        pref = list(r["response_prefix_token_ids"])
        if len(pref) != int(r["position"]) - 1:
            raise ValueError(f"{key}: prefix length {len(pref)} != position-1 ({r['position'] - 1})")
        if len(pref) > len(g["longest"]):
            if g["longest"] and pref[: len(g["longest"])] != g["longest"]:
                raise ValueError(f"{key}: saved prefixes are not nested")
            g["longest"] = pref
        elif pref != g["longest"][: len(pref)]:
            raise ValueError(f"{key}: saved prefixes are not nested")
    for g in groups.values():
        g["positions"] = sorted(set(g["positions"]))
    return groups


@torch.inference_mode()
def next_token_logprobs_at_positions(
    model, prompt_ids: List[int], response_prefix: List[int], positions: Sequence[int], device: torch.device
) -> torch.Tensor:
    """Return FP32 log-probs [len(positions), V] for response positions (1-based) given the prompt.

    Position pos is predicted from prompt + response[:pos-1], i.e. from logits at index
    len(prompt) + pos - 2 of the concatenated input.
    """
    ids = torch.tensor([prompt_ids + response_prefix], dtype=torch.long, device=device)
    logits = model(input_ids=ids, use_cache=False).logits[0]
    idx = torch.tensor([len(prompt_ids) + p - 2 for p in positions], dtype=torch.long, device=device)
    return F.log_softmax(logits.index_select(0, idx).float(), dim=-1)


def pairwise_alignment(logp_target: torch.Tensor, logq_draft: torch.Tensor) -> Dict[str, np.ndarray]:
    """Per-position forward KL(p||q), reverse KL(q||p), TV, greedy agreement, expected acceptance 1-TV."""
    p = logp_target.exp()
    q = logq_draft.exp()
    fwd = torch.sum(p * (logp_target - logq_draft), dim=-1)
    rev = torch.sum(q * (logq_draft - logp_target), dim=-1)
    tv = 0.5 * torch.sum((p - q).abs(), dim=-1)
    agree = (logp_target.argmax(dim=-1) == logq_draft.argmax(dim=-1)).float()
    return {
        "forward_kl": fwd.cpu().numpy(),
        "reverse_kl": rev.cpu().numpy(),
        "tv": tv.cpu().numpy(),
        "greedy_agree": agree.cpu().numpy(),
        "expected_accept": (1.0 - tv).cpu().numpy(),
    }


METRIC_NAMES = ("forward_kl", "reverse_kl", "tv", "greedy_agree", "expected_accept")


def summarize_position_rows(rows: List[Dict[str, Any]], keys: Sequence[str]) -> List[Dict[str, Any]]:
    """Token-weighted means of metrics grouped by `keys` (each row is one saved prefix position)."""
    buckets: Dict[Tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[tuple(r[k] for k in keys)].append(r)
    out = []
    for kv, rs in sorted(buckets.items(), key=lambda x: tuple(str(v) for v in x[0])):
        rec = {k: v for k, v in zip(keys, kv)}
        rec["n_positions"] = len(rs)
        rec["n_prompts"] = len({r["prompt_id"] for r in rs})
        for m in METRIC_NAMES:
            rec[m] = float(np.mean([r[m] for r in rs]))
        out.append(rec)
    return out


def paired_bootstrap_mean_diff(
    a: Sequence[float], b: Sequence[float], n_resamples: int = 2000, seed: int = 6304
) -> Dict[str, Any]:
    """Paired 95% bootstrap CI of mean(a - b) over matched units (e.g. prompts)."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.shape != b_arr.shape:
        raise ValueError("paired bootstrap requires equal-length inputs")
    n = len(a_arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    d = (a_arr[idx] - b_arr[idx]).mean(axis=1)
    return {
        "n": n,
        "n_resamples": n_resamples,
        "mean_a": float(a_arr.mean()),
        "mean_b": float(b_arr.mean()),
        "diff_point": float((a_arr - b_arr).mean()),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
    }


def bootstrap_mean_ci(x: Sequence[float], n_resamples: int = 2000, seed: int = 6304) -> Dict[str, Any]:
    """95% bootstrap CI of a mean over units (e.g. per-prompt throughput ratios)."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    m = arr[idx].mean(axis=1)
    return {
        "n": n,
        "mean": float(arr.mean()),
        "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))],
    }


def bank_sampling_positions(prompt_id: str, bank: str, seq_len: int) -> List[int]:
    """Position-selection rule copied from the course `setup_data.py --prefix-banks` so student-generated
    banks (exact-speculative, trained-student rollouts) use identical stratification:
    8 from [1,16], 8 from [17,32], 16 from [33,64], 16 from [65,192] (capped by the response length)."""
    import random

    rng = random.Random(f"PA4-banks-v1:6304:{prompt_id}:{bank}")
    positions: List[int] = []
    for lo, hi, n in ((1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)):
        candidates = list(range(lo, min(hi, seq_len) + 1))
        positions.extend(sorted(rng.sample(candidates, min(n, len(candidates)))))
    return positions


def records_from_sequence(
    prompt_id: str, domain: str, bank: str, prompt: str, seq: List[int], extra: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """Build bank records (same schema as the course bank) from one sampled response."""
    out = []
    for pos in bank_sampling_positions(prompt_id, bank, len(seq)):
        rec = {
            "prompt_id": prompt_id,
            "domain": domain,
            "bank": bank,
            "position": pos,
            "prompt": prompt,
            "response_prefix_token_ids": seq[: pos - 1],
            "source_length": len(seq),
        }
        if extra:
            rec.update(extra)
        out.append(rec)
    return out
