"""Paired bootstrap confidence intervals and calibration-vs-test diagnostics."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr


def paired_bootstrap_perplexity_diff(
    windows_a: List[Dict[str, Any]],
    windows_b: List[Dict[str, Any]],
    n_resamples: int = 2000,
    seed: int = 6304,
) -> Dict[str, Any]:
    """Paired 95% bootstrap CI for (method A - method B) resampling whole fixed windows.

    Recomputes pooled token NLL before exponentiating on every bootstrap sample.
    """
    if len(windows_a) != len(windows_b):
        raise ValueError("Window lists must have identical lengths for paired bootstrap")
    m = len(windows_a)
    nll_a = np.array([w["nll_sum"] for w in windows_a], dtype=np.float64)
    nll_b = np.array([w["nll_sum"] for w in windows_b], dtype=np.float64)
    toks = np.array([w["scored_tokens"] for w in windows_a], dtype=np.float64)

    obs_nll_a = float(nll_a.sum() / toks.sum())
    obs_nll_b = float(nll_b.sum() / toks.sum())
    obs_ppl_a = math.exp(obs_nll_a)
    obs_ppl_b = math.exp(obs_nll_b)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_resamples, m))
    sum_tok = toks[idx].sum(axis=1)
    boot_nll_a = nll_a[idx].sum(axis=1) / sum_tok
    boot_nll_b = nll_b[idx].sum(axis=1) / sum_tok
    boot_ppl_a = np.exp(boot_nll_a)
    boot_ppl_b = np.exp(boot_nll_b)

    diff_ppl = boot_ppl_a - boot_ppl_b
    diff_nll = boot_nll_a - boot_nll_b
    return {
        "n_windows": m,
        "n_resamples": n_resamples,
        "seed": seed,
        "ppl_a": obs_ppl_a,
        "ppl_b": obs_ppl_b,
        "diff_ppl_point": obs_ppl_a - obs_ppl_b,
        "diff_ppl_ci95": [float(np.percentile(diff_ppl, 2.5)), float(np.percentile(diff_ppl, 97.5))],
        "diff_nll_point": obs_nll_a - obs_nll_b,
        "diff_nll_ci95": [float(np.percentile(diff_nll, 2.5)), float(np.percentile(diff_nll, 97.5))],
    }


def paired_bootstrap_hellaswag_diff(
    examples_a: List[Dict[str, Any]],
    examples_b: List[Dict[str, Any]],
    n_resamples: int = 2000,
    seed: int = 6304,
) -> Dict[str, Any]:
    """Paired 95% bootstrap CI for (method A - method B) over matched HellaSwag examples."""
    n = min(len(examples_a), len(examples_b))
    a_sub = examples_a[:n]
    b_sub = examples_b[:n]
    for ea, eb in zip(a_sub, b_sub):
        if ea["order"] != eb["order"]:
            raise ValueError("HellaSwag example order mismatch in paired bootstrap")

    raw_a = np.array([e["raw_correct"] for e in a_sub], dtype=np.float64)
    raw_b = np.array([e["raw_correct"] for e in b_sub], dtype=np.float64)
    norm_a = np.array([e["norm_correct"] for e in a_sub], dtype=np.float64)
    norm_b = np.array([e["norm_correct"] for e in b_sub], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    diff_raw = (raw_a[idx] - raw_b[idx]).mean(axis=1)
    diff_norm = (norm_a[idx] - norm_b[idx]).mean(axis=1)

    return {
        "num_examples": n,
        "n_resamples": n_resamples,
        "seed": seed,
        "acc_a": float(raw_a.mean()),
        "acc_b": float(raw_b.mean()),
        "diff_acc_point": float(raw_a.mean() - raw_b.mean()),
        "diff_acc_ci95": [float(np.percentile(diff_raw, 2.5)), float(np.percentile(diff_raw, 97.5))],
        "acc_norm_a": float(norm_a.mean()),
        "acc_norm_b": float(norm_b.mean()),
        "diff_acc_norm_point": float(norm_a.mean() - norm_b.mean()),
        "diff_acc_norm_ci95": [float(np.percentile(diff_norm, 2.5)), float(np.percentile(diff_norm, 97.5))],
    }


def compute_correlation_diagnostic(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    """Compute Pearson and Spearman correlation between two paired vectors."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) < 3 or np.all(xa == xa[0]) or np.all(ya == ya[0]):
        return {"n": len(xa), "pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None}
    pr = pearsonr(xa, ya)
    sr = spearmanr(xa, ya)
    return {
        "n": len(xa),
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "spearman_rho": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
    }
