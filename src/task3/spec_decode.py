"""Exact speculative sampling (Leviathan et al., 2023): core accept/reject rule, toy Markov
verification, and a batch-1 real-model decoder with KV-cache rollback and per-round timing.

Conventions
-----------
* Distributions are temperature-adjusted softmax probabilities in FP32 over the common full
  vocabulary (top-p = 1, so no truncation).
* Each model's KV cache always covers a prefix ``committed[:L]`` of the committed sequence. At the
  start of a round the tokens ``committed[L:]`` (1 or 2 "pending" tokens) are fed together with the
  new proposals, so no logits ever need to be carried across rounds.
* After a round with ``n_acc`` accepted proposals the target cache is cropped to
  ``len(committed_before) + n_acc`` and the draft cache to at most that length, so both caches
  represent exactly the returned continuation (minus its final token, which is still pending).
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------------
# Core accept / reject / residual rule (shared by the toy check and the real decoder)
# ----------------------------------------------------------------------------------------------

def probs_from_logits(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Temperature-adjusted FP32 softmax over the last dimension (top-p = 1)."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0 for exact speculative sampling")
    return F.softmax(logits.float() / temperature, dim=-1)


def verify_proposals(
    p: torch.Tensor,
    q: torch.Tensor,
    proposals: torch.Tensor,
    generator: Optional[torch.Generator],
    residual_mode: str = "exact",
) -> Tuple[int, int, bool]:
    """Apply exact speculative acceptance to one round.

    Args:
        p: target probabilities, shape [g + 1, V] (row i is p(. | h, x_<i+1); row g is the bonus row).
        q: draft probabilities, shape [g, V] (row i is the distribution x_{i+1} was sampled from).
        proposals: LongTensor [g] of drafted tokens.
        generator: torch.Generator on the tensors' device (None -> global RNG).
        residual_mode: "exact" samples a rejection from norm([p - q]_+); "buggy_p" (negative control)
            samples it from p instead, which biases the output distribution.

    Returns:
        (n_accepted, next_token, was_bonus) where next_token is the residual sample after the first
        rejection, or the bonus sample from p[g] when all g proposals are accepted.
    """
    if residual_mode not in ("exact", "buggy_p"):
        raise ValueError(f"Unknown residual_mode={residual_mode}")
    g = int(proposals.shape[0])
    if g > 0:
        idx = torch.arange(g, device=p.device)
        p_x = p[idx, proposals]
        q_x = q[idx, proposals]
        u = torch.rand(g, generator=generator, device=p.device, dtype=torch.float32)
        # accept x_i  <=>  u_i < min(1, p_x / q_x)  <=>  u_i * q_x < p_x  (q_x > 0 since x ~ q)
        accept = u * q_x < p_x
        rejected = (~accept).nonzero()
        n_acc = int(rejected[0].item()) if rejected.numel() > 0 else g
    else:
        n_acc = 0

    if n_acc < g:
        if residual_mode == "exact":
            resid = torch.clamp(p[n_acc] - q[n_acc], min=0.0)
            total = resid.sum()
            # total == 0 only if p == q at this prefix, in which case rejection has probability 0.
            dist = resid / total if float(total.item()) > 0.0 else p[n_acc]
        else:
            dist = p[n_acc]
        nxt = int(torch.multinomial(dist, 1, generator=generator).item())
        return n_acc, nxt, False

    nxt = int(torch.multinomial(p[g], 1, generator=generator).item())
    return n_acc, nxt, True


# ----------------------------------------------------------------------------------------------
# Toy multi-step Markov verification (exact joint distribution is computable)
# ----------------------------------------------------------------------------------------------

TOY_TARGET_INIT = (0.5, 0.3, 0.2)
TOY_TARGET_TRANS = ((0.6, 0.3, 0.1), (0.2, 0.5, 0.3), (0.3, 0.2, 0.5))
TOY_DRAFT_INIT = (0.2, 0.3, 0.5)
TOY_DRAFT_TRANS = ((0.2, 0.3, 0.5), (0.5, 0.2, 0.3), (0.4, 0.4, 0.2))


def _toy_dist(init: Sequence[float], trans: Sequence[Sequence[float]], prefix: Sequence[int]) -> torch.Tensor:
    row = init if len(prefix) == 0 else trans[prefix[-1]]
    return torch.tensor(row, dtype=torch.float32)


def toy_exact_joint(seq_len: int = 3) -> Dict[Tuple[int, ...], float]:
    """Exact target joint probabilities of all 3^seq_len sequences."""
    out: Dict[Tuple[int, ...], float] = {}
    for flat in range(3 ** seq_len):
        seq = []
        v = flat
        for _ in range(seq_len):
            seq.append(v % 3)
            v //= 3
        seq = tuple(reversed(seq))
        prob = TOY_TARGET_INIT[seq[0]]
        for a, b in zip(seq[:-1], seq[1:]):
            prob *= TOY_TARGET_TRANS[a][b]
        out[seq] = prob
    return out


def toy_speculative_sample(
    gamma: int, seq_len: int, generator: torch.Generator, residual_mode: str = "exact"
) -> Tuple[Tuple[int, ...], List[Dict[str, int]]]:
    """Generate one toy sequence with exact speculative sampling and final-token truncation."""
    seq: List[int] = []
    rounds: List[Dict[str, int]] = []
    while len(seq) < seq_len:
        remaining = seq_len - len(seq)
        g = min(gamma, remaining - 1)
        props: List[int] = []
        q_rows: List[torch.Tensor] = []
        for _ in range(g):
            q_i = _toy_dist(TOY_DRAFT_INIT, TOY_DRAFT_TRANS, seq + props)
            x = int(torch.multinomial(q_i, 1, generator=generator).item())
            props.append(x)
            q_rows.append(q_i)
        p_rows = [_toy_dist(TOY_TARGET_INIT, TOY_TARGET_TRANS, seq + props[:i]) for i in range(g + 1)]
        p = torch.stack(p_rows)
        q = torch.stack(q_rows) if q_rows else torch.zeros((0, 3))
        n_acc, nxt, bonus = verify_proposals(
            p, q, torch.tensor(props, dtype=torch.long), generator, residual_mode=residual_mode
        )
        seq.extend(props[:n_acc] + [nxt])
        rounds.append({"gamma_eff": g, "n_accepted": n_acc, "bonus": int(bonus)})
    return tuple(seq[:seq_len]), rounds


def run_toy_chi_square(
    n_samples: int = 100_000,
    gamma: int = 2,
    seq_len: int = 3,
    seed: int = 6304,
    residual_mode: str = "exact",
) -> Dict[str, Any]:
    """Pearson chi-square goodness-of-fit of empirical joint sequence frequencies vs exact target."""
    from scipy.stats import chisquare

    gen = torch.Generator().manual_seed(seed)
    joint = toy_exact_joint(seq_len)
    keys = sorted(joint)
    counts = {k: 0 for k in keys}
    n_rounds = 0
    n_bonus = 0
    n_one_token_rounds = 0
    for _ in range(n_samples):
        seq, rounds = toy_speculative_sample(gamma, seq_len, gen, residual_mode=residual_mode)
        counts[seq] += 1
        n_rounds += len(rounds)
        n_bonus += sum(r["bonus"] for r in rounds)
        n_one_token_rounds += sum(1 for r in rounds if r["gamma_eff"] == 0)
    obs = np.array([counts[k] for k in keys], dtype=np.float64)
    exp = np.array([joint[k] * n_samples for k in keys], dtype=np.float64)
    stat = chisquare(obs, exp)
    return {
        "residual_mode": residual_mode,
        "n_samples": n_samples,
        "gamma": gamma,
        "seq_len": seq_len,
        "seed": seed,
        "min_expected_count": float(exp.min()),
        "chi2_statistic": float(stat.statistic),
        "dof": len(keys) - 1,
        "p_value": float(stat.pvalue),
        "rejected_at_0.01": bool(stat.pvalue < 0.01),
        "n_rounds": n_rounds,
        "n_fully_accepted_bonus_rounds": n_bonus,
        "n_one_token_target_only_rounds": n_one_token_rounds,
        "table": [
            {"sequence": list(k), "exact_prob": joint[k], "empirical_freq": counts[k] / n_samples}
            for k in keys
        ],
    }


# ----------------------------------------------------------------------------------------------
# Real-model batch-1 decoders
# ----------------------------------------------------------------------------------------------

def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cache_len(cache) -> int:
    return 0 if cache is None else int(cache.get_seq_length())


@torch.inference_mode()
def _forward(model, ids: List[int], cache, device: torch.device, keep: int):
    """Feed `ids` after `cache`; return (cache, logits[keep, V] or None)."""
    from transformers import DynamicCache

    if cache is None:
        cache = DynamicCache()
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    out = model(input_ids=inp, past_key_values=cache, use_cache=True, logits_to_keep=max(keep, 1))
    logits = out.logits[0, -keep:, :] if keep > 0 else None
    return out.past_key_values, logits


class _Timer:
    """Accumulates CUDA-synchronized wall-clock time per named segment."""

    def __init__(self, device: torch.device, enabled: bool):
        self.device = device
        self.enabled = enabled
        self.totals: Dict[str, float] = {}
        self._t0 = 0.0

    def start(self) -> None:
        if self.enabled:
            _sync(self.device)
            self._t0 = time.perf_counter()

    def stop(self, name: str) -> None:
        if self.enabled:
            _sync(self.device)
            self.totals[name] = self.totals.get(name, 0.0) + (time.perf_counter() - self._t0)


def _finalize_new_tokens(
    new: List[int], eos_ids: Sequence[int], ignore_eos: bool
) -> Tuple[List[int], bool]:
    if ignore_eos:
        return new, False
    for i, t in enumerate(new):
        if t in eos_ids:
            return new[: i + 1], True
    return new, False


@torch.inference_mode()
def speculative_generate(
    target,
    draft,
    prompt_ids: List[int],
    gamma: int,
    max_new_tokens: int,
    eos_ids: Sequence[int],
    seed: int,
    device: torch.device,
    temperature: float = 1.0,
    ignore_eos: bool = False,
    timing: bool = False,
    residual_mode: str = "exact",
    debug_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Exact speculative sampling with KV-cache rollback (batch size 1, so no padding is involved).

    `debug_hook`, if given, is called every round with the committed sequence before the round, the
    proposals and the p/q rows actually used, so tests can compare them with uncached forwards.
    """
    gen = torch.Generator(device=device).manual_seed(int(seed))
    timer = _Timer(device, timing)
    t_total0 = time.perf_counter()
    if timing:
        _sync(device)
        t_total0 = time.perf_counter()

    committed: List[int] = list(prompt_ids)
    n_prompt = len(committed)

    timer.start()
    t_cache, _ = _forward(target, committed[:-1], None, device, keep=0)
    d_cache, _ = _forward(draft, committed[:-1], None, device, keep=0)
    timer.stop("prefill")

    rounds: List[Dict[str, Any]] = []
    draft_passes = 0
    target_passes = 0
    finished_eos = False

    while True:
        produced = len(committed) - n_prompt
        remaining = max_new_tokens - produced
        if remaining <= 0 or finished_eos:
            break
        g = min(gamma, remaining - 1)
        base = len(committed)

        # 1) Draft proposals
        timer.start()
        props: List[int] = []
        q_rows: List[torch.Tensor] = []
        if g > 0:
            pending = committed[_cache_len(d_cache):]
            d_cache, logits = _forward(draft, pending, d_cache, device, keep=1)
            draft_passes += 1
            for i in range(g):
                q_i = probs_from_logits(logits[-1], temperature)
                x = int(torch.multinomial(q_i, 1, generator=gen).item())
                props.append(x)
                q_rows.append(q_i)
                if i + 1 < g:
                    d_cache, logits = _forward(draft, [x], d_cache, device, keep=1)
                    draft_passes += 1
        timer.stop("draft_propose")

        # 2) Single target verification pass over pending + proposals
        timer.start()
        pending_t = committed[_cache_len(t_cache):]
        t_cache, t_logits = _forward(target, pending_t + props, t_cache, device, keep=g + 1)
        target_passes += 1
        p = probs_from_logits(t_logits, temperature)
        timer.stop("target_verify")

        # 3) Accept / residual / bonus
        timer.start()
        q = torch.stack(q_rows) if q_rows else p.new_zeros((0, p.shape[-1]))
        prop_t = torch.tensor(props, dtype=torch.long, device=device)
        n_acc, nxt, bonus = verify_proposals(p, q, prop_t, gen, residual_mode=residual_mode)
        timer.stop("accept_residual")
        if debug_hook is not None:
            debug_hook({"committed": list(committed), "proposals": list(props), "p": p, "q": q,
                        "n_accepted": n_acc, "next_token": nxt})

        # 4) Commit and roll back caches to the returned continuation
        timer.start()
        new_raw = props[:n_acc] + [nxt]
        new, hit_eos = _finalize_new_tokens(new_raw, eos_ids, ignore_eos)
        committed.extend(new)
        keep_len = base + n_acc
        t_cache.crop(keep_len)
        if _cache_len(d_cache) > keep_len:
            d_cache.crop(keep_len)
        timer.stop("cache_rollback")

        rounds.append(
            {
                "gamma_eff": g,
                "n_accepted": n_acc,
                "n_examined": n_acc + (1 if n_acc < g else 0),
                "bonus": bool(bonus),
                "n_emitted": len(new),
                "eos_truncated": bool(hit_eos and len(new) < len(new_raw)),
            }
        )
        if hit_eos:
            finished_eos = True

    if timing:
        _sync(device)
    total_s = time.perf_counter() - t_total0
    out_ids = committed[n_prompt:]
    accepted = sum(r["n_accepted"] for r in rounds)
    examined = sum(r["n_examined"] for r in rounds)
    proposed = sum(r["gamma_eff"] for r in rounds)
    seg = dict(timer.totals)
    res = {
        "output_ids": out_ids,
        "n_output_tokens": len(out_ids),
        "stopped_by": "eos" if finished_eos else "length",
        "rounds": rounds,
        "n_rounds": len(rounds),
        "accepted": accepted,
        "examined": examined,
        "proposed": proposed,
        "accepted_per_examined": accepted / examined if examined else None,
        "accepted_per_proposed": accepted / proposed if proposed else None,
        "mean_accepted_prefix_per_verification": accepted / len(rounds) if rounds else None,
        "target_passes": target_passes,
        "target_passes_per_output_token": target_passes / len(out_ids) if out_ids else None,
        "draft_forward_passes": draft_passes,
        "total_s": total_s,
    }
    if timing:
        seg_sum = sum(seg.values())
        res["time_s"] = {**seg, "host_overhead": max(total_s - seg_sum, 0.0), "total": total_s}
        decode_s = total_s - seg.get("prefill", 0.0)
        res["decode_tokens_per_s"] = len(out_ids) / decode_s if decode_s > 0 and out_ids else None
        res["end_to_end_tokens_per_s"] = len(out_ids) / total_s if total_s > 0 and out_ids else None
    return res


@torch.inference_mode()
def target_only_generate(
    model,
    prompt_ids: List[int],
    max_new_tokens: int,
    eos_ids: Sequence[int],
    seed: int,
    device: torch.device,
    temperature: float = 1.0,
    ignore_eos: bool = False,
    timing: bool = False,
) -> Dict[str, Any]:
    """Ordinary autoregressive temperature sampling with one model forward per output token."""
    gen = torch.Generator(device=device).manual_seed(int(seed))
    timer = _Timer(device, timing)
    if timing:
        _sync(device)
    t_total0 = time.perf_counter()

    committed = list(prompt_ids)
    n_prompt = len(committed)
    timer.start()
    cache, _ = _forward(model, committed[:-1], None, device, keep=0)
    timer.stop("prefill")

    passes = 0
    stopped = "length"
    timer.start()
    while len(committed) - n_prompt < max_new_tokens:
        pending = committed[_cache_len(cache):]
        cache, logits = _forward(model, pending, cache, device, keep=1)
        passes += 1
        tok = int(torch.multinomial(probs_from_logits(logits[-1], temperature), 1, generator=gen).item())
        committed.append(tok)
        if not ignore_eos and tok in eos_ids:
            stopped = "eos"
            break
    timer.stop("decode")
    if timing:
        _sync(device)
    total_s = time.perf_counter() - t_total0
    out_ids = committed[n_prompt:]
    res = {
        "output_ids": out_ids,
        "n_output_tokens": len(out_ids),
        "stopped_by": stopped,
        "forward_passes": passes,
        "total_s": total_s,
    }
    if timing:
        res["time_s"] = {**timer.totals, "total": total_s}
        dec = timer.totals.get("decode", 0.0)
        res["decode_tokens_per_s"] = len(out_ids) / dec if dec > 0 and out_ids else None
        res["end_to_end_tokens_per_s"] = len(out_ids) / total_s if total_s > 0 and out_ids else None
    return res


@torch.inference_mode()
def measure_step_costs(
    target,
    draft,
    context_ids: List[int],
    gammas: Sequence[int],
    device: torch.device,
    warmup: int = 3,
    reps: int = 10,
) -> Dict[str, Any]:
    """Isolated single-step draft/target decode cost and gamma-token verification cost at one context length.

    Returns mean milliseconds for: target 1-token step, draft 1-token step, target (gamma+1)-token
    verification pass, plus c = draft/target and v_gamma = verify/target ratios.
    """
    def _bench(model, n_new: int) -> float:
        base_cache, _ = _forward(model, context_ids, None, device, keep=0)
        L = _cache_len(base_cache)
        new_ids = context_ids[-n_new:] if n_new <= len(context_ids) else context_ids[:n_new]
        times = []
        for r in range(warmup + reps):
            _sync(device)
            t0 = time.perf_counter()
            _forward(model, new_ids, base_cache, device, keep=n_new)
            _sync(device)
            dt = time.perf_counter() - t0
            base_cache.crop(L)
            if r >= warmup:
                times.append(dt * 1000.0)
        del base_cache
        return float(np.mean(times))

    t_step = _bench(target, 1)
    d_step = _bench(draft, 1)
    out: Dict[str, Any] = {
        "context_len": len(context_ids),
        "target_step_ms": t_step,
        "draft_step_ms": d_step,
        "c": d_step / t_step,
        "verify": {},
    }
    for g in gammas:
        v_ms = _bench(target, g + 1)
        out["verify"][str(g)] = {"verify_ms": v_ms, "v": v_ms / t_step}
    return out


def predicted_speedup(alpha: float, gamma: int, c: float, v: float) -> float:
    """S_hat = (1 + sum_{j=1..gamma} alpha^j) / (gamma * c + v)."""
    return (1.0 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even_alpha(gamma: int, c: float, v: float, grid: int = 100_001) -> Optional[float]:
    """Smallest alpha in [0, 1] with 1 + sum_j alpha^j > gamma*c + v, or None if none exists."""
    alphas = np.linspace(0.0, 1.0, grid)
    lhs = 1.0 + sum(alphas ** j for j in range(1, gamma + 1))
    ok = np.nonzero(lhs > gamma * c + v)[0]
    return float(alphas[ok[0]]) if ok.size else None
