"""Aggregate Task 3 stage outputs into report-ready JSON/CSV tables (CPU only)."""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .config import (
    BOOTSTRAP_RESAMPLES,
    DRAFT_NAMES,
    GAMMAS,
    METHODS,
    SEED,
    TRAIN_SEEDS,
    run_name,
)
from .data import output_length_bin
from .metrics import (
    METRIC_NAMES,
    bootstrap_mean_ci,
    paired_bootstrap_mean_diff,
    summarize_position_rows,
)
from .spec_decode import break_even_alpha, predicted_speedup

RUNS = [run_name(m, s) for m in METHODS for s in TRAIN_SEEDS]


def _load(path: Path) -> Optional[Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _load_gz(path: Path) -> Optional[List[Dict[str, Any]]]:
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def _mean(xs: Sequence[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


# ----------------------------------------------------------------------------------------------
# Distillation
# ----------------------------------------------------------------------------------------------

def analyze_distillation(out: Path) -> Dict[str, Any]:
    pool = _load(out / "teacher_pool.json")
    rows, curves = [], []
    for run in RUNS:
        ts = _load(out / "runs" / run / "training_summary.json")
        mg = _load(out / "runs" / run / "merge.json")
        if ts is None:
            continue
        tail = [u["loss_kl_per_token"] for u in ts["updates"][-10:]]
        row = {
            "run": run, "method": ts["method"], "seed": ts["seed"],
            "base_params": ts["base_params"], "adapter_trainable_params": ts["adapter_trainable_params"],
            "teacher_scored_tokens": ts["teacher_scored_tokens"], "math_tokens": ts["math_tokens"],
            "short_tokens": ts["short_tokens"], "n_presentations": ts["n_presentations"],
            "n_updates": ts["n_updates"], "n_skipped_updates": ts["n_skipped_updates"],
            "n_truncated_by_quota": ts["n_truncated_by_quota"], "n_cap_terminated": ts["n_cap_terminated"],
            "mean_math_response_tokens": ts["mean_response_tokens"]["math"],
            "mean_short_response_tokens": ts["mean_response_tokens"]["short"],
            "first_update_loss": ts["updates"][0]["loss_kl_per_token"] if ts["updates"] else None,
            "final10_mean_loss": _mean(tail),
            "student_rollout_s": ts["time_s"]["student_rollout"],
            "teacher_scoring_s": ts["time_s"]["teacher_scoring"],
            "student_fwd_bwd_update_s": ts["time_s"]["student_forward_backward_update"],
            "training_loop_total_s": ts["time_s"]["total_training_loop"],
            "teacher_pool_generation_s": (pool["teacher_generation_s"] if (pool and ts["method"] == "off_policy") else 0.0),
            "merge_s": mg["merge_s"] if mg else None,
            "merged_vs_unmerged_max_abs_logit_diff": mg["merged_vs_unmerged_max_abs_logit_diff"] if mg else None,
            "merged_vs_unmerged_max_kl": mg["merged_vs_unmerged_max_kl"] if mg else None,
            "peak_allocated_bytes": ts["peak_allocated_bytes"],
        }
        row["upfront_total_s"] = row["training_loop_total_s"] + row["teacher_pool_generation_s"] + (row["merge_s"] or 0.0)
        rows.append(row)
        for u in ts["updates"]:
            curves.append({"run": run, "method": ts["method"], "seed": ts["seed"], **u})
    seed_disp = {}
    for m in METHODS:
        vals = [r["final10_mean_loss"] for r in rows if r["method"] == m and r["final10_mean_loss"] is not None]
        if vals:
            seed_disp[m] = {"final10_loss_per_seed": vals, "mean": float(np.mean(vals)),
                            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None}
    _write_csv(out / "analysis" / "distillation_summary.csv", rows)
    _write_csv(out / "analysis" / "distillation_curves.csv", curves)
    return {
        "runs": rows,
        "seed_dispersion_final_loss": seed_disp,
        "teacher_pool": None if pool is None else {
            "n_responses": pool["n_responses"], "n_tokens_generated": pool["n_tokens_generated"],
            "teacher_generation_s": pool["teacher_generation_s"],
            "n_cap_terminated": sum(e["termination"] == "length" for e in pool["entries"]),
        },
    }


# ----------------------------------------------------------------------------------------------
# Distribution alignment on common prefixes
# ----------------------------------------------------------------------------------------------

def analyze_alignment(out: Path, tokenizer) -> Dict[str, Any]:
    rows = _load_gz(out / "bank_metrics.jsonl.gz")
    if rows is None:
        return {"missing": "bank_metrics.jsonl.gz"}
    for r in rows:
        r["range"] = "short_1_64" if r["position"] <= 64 else "long_65_192"

    by_bank = summarize_position_rows(rows, ["draft", "bank", "range"])
    by_workload = summarize_position_rows(rows, ["draft", "bank", "workload", "range"])
    by_posbin = summarize_position_rows(rows, ["draft", "bank", "workload", "position_bin"])
    _write_csv(out / "analysis" / "alignment_by_bank.csv", by_bank)
    _write_csv(out / "analysis" / "alignment_by_workload.csv", by_workload)
    _write_csv(out / "analysis" / "alignment_by_position_bin.csv", by_posbin)

    # Per-prompt means (positions 1..64) for paired comparisons on identical prefixes.
    per_prompt: Dict[tuple, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["position"] <= 64:
            for m in METRIC_NAMES:
                per_prompt[(r["bank"], r["draft"], r["prompt_id"])][m].append(r[m])
    banks = sorted({r["bank"] for r in rows})
    prompts_by_bank = {b: sorted({r["prompt_id"] for r in rows if r["bank"] == b}) for b in banks}

    def _vec(bank, draft, metric):
        return [float(np.mean(per_prompt[(bank, draft, p)][metric])) for p in prompts_by_bank[bank]]

    paired = []
    comparisons = [(run, "original") for run in RUNS] + [
        (run_name("on_policy", s), run_name("off_policy", s)) for s in TRAIN_SEEDS]
    for bank in banks:
        for a, b in comparisons:
            for metric in ("expected_accept", "forward_kl", "reverse_kl", "tv"):
                res = paired_bootstrap_mean_diff(_vec(bank, a, metric), _vec(bank, b, metric), BOOTSTRAP_RESAMPLES, SEED)
                paired.append({"bank": bank, "draft_a": a, "draft_b": b, "metric": metric, "positions": "1-64", **res})
    _write_csv(out / "analysis" / "alignment_paired_bootstrap.csv", paired)

    # Seed dispersion: per method and bank, metric per seed and across-seed std.
    dispersion = []
    for bank in banks:
        for m in METHODS:
            for metric in ("expected_accept", "forward_kl"):
                vals = [np.mean(_vec(bank, run_name(m, s), metric)) for s in TRAIN_SEEDS]
                dispersion.append({"bank": bank, "method": m, "metric": metric,
                                   "per_seed": [float(v) for v in vals], "mean": float(np.mean(vals)),
                                   "std": float(np.std(vals, ddof=1))})
    _write_csv(out / "analysis" / "alignment_seed_dispersion.csv", dispersion)

    # Distributional consistency: teacher bank vs exact-speculative bank (same target-prefix law).
    consistency = {}
    if "teacher" in banks and "exact_spec_original_gamma4" in banks:
        common = sorted(set(prompts_by_bank["teacher"]) & set(prompts_by_bank["exact_spec_original_gamma4"]))
        for d in DRAFT_NAMES:
            a = [float(np.mean(per_prompt[("exact_spec_original_gamma4", d, p)]["expected_accept"])) for p in common]
            b = [float(np.mean(per_prompt[("teacher", d, p)]["expected_accept"])) for p in common]
            consistency[d] = paired_bootstrap_mean_diff(a, b, BOOTSTRAP_RESAMPLES, SEED)
        from scipy.stats import ks_2samp

        lens = {}
        for bank in ("teacher", "exact_spec_original_gamma4"):
            meta = _load(out / "banks" / f"{bank}_meta.json")
            if meta:
                lens[bank] = meta["source_lengths"]
        if len(lens) == 2:
            ks = ks_2samp(lens["teacher"], lens["exact_spec_original_gamma4"])
            consistency["response_length_ks"] = {
                "teacher_mean_len": float(np.mean(lens["teacher"])),
                "spec_mean_len": float(np.mean(lens["exact_spec_original_gamma4"])),
                "ks_statistic": float(ks.statistic), "p_value": float(ks.pvalue)}

    # Aligned prefix-level disagreements: largest |TV(on) - TV(off)| at the same teacher-bank prefix.
    disagreements = []
    if tokenizer is not None:
        recs = _load_gz(out / "banks" / "teacher.jsonl.gz") or []
        prefix_of = {(r["prompt_id"], r["position"]): r["response_prefix_token_ids"] for r in recs}
        idx = {(r["draft"], r["prompt_id"], r["position"]): r for r in rows if r["bank"] == "teacher"}
        a_n, b_n = run_name("on_policy", TRAIN_SEEDS[0]), run_name("off_policy", TRAIN_SEEDS[0])
        cand = []
        for (d, pid, pos), r in idx.items():
            if d != a_n or (b_n, pid, pos) not in idx:
                continue
            cand.append((abs(r["tv"] - idx[(b_n, pid, pos)]["tv"]), pid, pos))
        for _, pid, pos in sorted(cand, reverse=True)[:12]:
            pref = prefix_of.get((pid, pos), [])
            ent = {"prompt_id": pid, "position": pos,
                   "prefix_tail_text": tokenizer.decode(pref[-24:]),
                   "target_top1": tokenizer.decode([idx[(a_n, pid, pos)]["target_top1"]])}
            for d in DRAFT_NAMES:
                if (d, pid, pos) in idx:
                    rr = idx[(d, pid, pos)]
                    ent[d] = {"tv": rr["tv"], "draft_top1": tokenizer.decode([rr["draft_top1"]])}
            disagreements.append(ent)

    return {"by_bank": by_bank, "paired_bootstrap": paired, "seed_dispersion": dispersion,
            "teacher_vs_spec_consistency": consistency, "aligned_disagreements": disagreements}


# ----------------------------------------------------------------------------------------------
# Speculative execution
# ----------------------------------------------------------------------------------------------

def _cost_lookup(step_costs: List[Dict[str, Any]], draft: str, ctx_len: float) -> Optional[Dict[str, Any]]:
    cands = [r for r in step_costs if r["draft"] == draft]
    if not cands:
        return None
    return min(cands, key=lambda r: abs(r["context_len"] - ctx_len))


def _condition_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    acc = sum(r["spec"]["accepted"] for r in rows)
    exa = sum(r["spec"]["examined"] for r in rows)
    pro = sum(r["spec"]["proposed"] for r in rows)
    rounds = sum(r["spec"]["n_rounds"] for r in rows)
    out_tok = sum(r["spec"]["n_output_tokens"] for r in rows)
    seg = defaultdict(float)
    for r in rows:
        for k, v in r["spec"].get("time_s", {}).items():
            seg[k] += v
    return {
        "n_runs": len(rows),
        "accepted_per_examined": acc / exa if exa else None,
        "accepted_per_proposed": acc / pro if pro else None,
        "mean_accepted_prefix_per_verification": acc / rounds if rounds else None,
        "target_passes_per_output_token": sum(r["spec"]["target_passes"] for r in rows) / out_tok if out_tok else None,
        "draft_passes_per_output_token": sum(r["spec"]["draft_forward_passes"] for r in rows) / out_tok if out_tok else None,
        "mean_output_tokens_spec": _mean([r["spec"]["n_output_tokens"] for r in rows]),
        "mean_output_tokens_target_only": _mean([r["target_only"]["n_output_tokens"] for r in rows]),
        "eos_frac_spec": _mean([float(r["spec"]["stopped_by"] == "eos") for r in rows]),
        "cap_truncated_frac_spec": _mean([float(r["spec"]["stopped_by"] == "length") for r in rows]),
        "mean_spec_tokens_per_s": _mean([r["spec"].get("end_to_end_tokens_per_s") for r in rows]),
        "mean_target_tokens_per_s": _mean([r["target_only"].get("end_to_end_tokens_per_s") for r in rows]),
        "mean_spec_latency_s": _mean([r["spec"]["total_s"] for r in rows]),
        "mean_target_latency_s": _mean([r["target_only"]["total_s"] for r in rows]),
        "mean_throughput_ratio": _mean([r["throughput_ratio_spec_over_target"] for r in rows]),
        "max_peak_allocated_bytes_spec": max((r["spec"].get("peak_allocated_bytes", 0) for r in rows), default=None),
        "max_peak_allocated_bytes_target_only": max((r["target_only"].get("peak_allocated_bytes", 0) for r in rows), default=None),
        "time_decomposition_s_total": dict(seg),
    }


def _per_prompt(rows: List[Dict[str, Any]], field: str) -> Dict[str, float]:
    acc = defaultdict(list)
    for r in rows:
        v = r["throughput_ratio_spec_over_target"] if field == "ratio" else (
            r["spec"]["accepted"] / r["spec"]["examined"] if field == "accept" and r["spec"]["examined"] else
            r["spec"]["total_s"] if field == "spec_s" else None)
        if v is not None:
            acc[r["prompt_id"]].append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def analyze_speed(out: Path, bank_alpha: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    step_costs = _load(out / "speed" / "step_costs.json") or []
    result: Dict[str, Any] = {"step_costs": step_costs}
    for label in ("main", "eos_ignore"):
        bench = _load(out / "speed" / f"{label}.json")
        if bench is None:
            continue
        rows = bench["rows"]
        conds = []
        for d in DRAFT_NAMES:
            for g in GAMMAS:
                rs = [r for r in rows if r["draft"] == d and r["gamma"] == g]
                if not rs:
                    continue
                s = _condition_summary(rs)
                ctx_len = _mean([r["prompt_len"] + 0.5 * r["spec"]["n_output_tokens"] for r in rs])
                cost = _cost_lookup(step_costs, d, ctx_len)
                rec = {"draft": d, "gamma": g, **{k: v for k, v in s.items() if k != "time_decomposition_s_total"},
                       "time_decomposition_s_total": s["time_decomposition_s_total"]}
                if cost:
                    c = cost["c"]
                    v = cost["verify"][str(g)]["v"]
                    rec.update({"cost_context_len_used": cost["context_len"], "c": c, "v_gamma": v,
                                "break_even_alpha": break_even_alpha(g, c, v)})
                    a_traj = s["accepted_per_examined"]
                    if a_traj is not None:
                        rec["S_hat_alpha_trajectory"] = predicted_speedup(a_traj, g, c, v)
                    a_bank = bank_alpha.get(d, {}).get("teacher")
                    if a_bank is not None:
                        rec["alpha_bank_teacher_1_64"] = a_bank
                        rec["S_hat_alpha_bank"] = predicted_speedup(a_bank, g, c, v)
                ratio_pp = _per_prompt(rs, "ratio")
                rec["measured_S_per_prompt_mean_ci"] = bootstrap_mean_ci(list(ratio_pp.values()), BOOTSTRAP_RESAMPLES, SEED)
                conds.append(rec)
        breakdown = []
        for d in DRAFT_NAMES:
            for g in GAMMAS:
                for key, fn in (("workload", lambda r: r["workload"]),
                                ("output_len_bin", lambda r: output_length_bin(r["spec"]["n_output_tokens"]))):
                    groups = defaultdict(list)
                    for r in rows:
                        if r["draft"] == d and r["gamma"] == g:
                            groups[fn(r)].append(r)
                    for gv, rs in sorted(groups.items()):
                        s = _condition_summary(rs)
                        breakdown.append({"draft": d, "gamma": g, "by": key, "group": gv,
                                          **{k: v for k, v in s.items() if k != "time_decomposition_s_total"}})
        paired = []
        for g in GAMMAS:
            comps = [(run, "original") for run in RUNS] + [
                (run_name("on_policy", s), run_name("off_policy", s)) for s in TRAIN_SEEDS]
            for a, b in comps:
                for field in ("ratio", "accept"):
                    pa = _per_prompt([r for r in rows if r["draft"] == a and r["gamma"] == g], field)
                    pb = _per_prompt([r for r in rows if r["draft"] == b and r["gamma"] == g], field)
                    keys = sorted(set(pa) & set(pb))
                    if keys:
                        res = paired_bootstrap_mean_diff([pa[k] for k in keys], [pb[k] for k in keys],
                                                         BOOTSTRAP_RESAMPLES, SEED)
                        paired.append({"gamma": g, "draft_a": a, "draft_b": b,
                                       "metric": "throughput_ratio" if field == "ratio" else "accepted_per_examined",
                                       **res})
        _write_csv(out / "analysis" / f"speed_{label}_conditions.csv", conds)
        _write_csv(out / "analysis" / f"speed_{label}_breakdown.csv", breakdown)
        _write_csv(out / "analysis" / f"speed_{label}_paired_bootstrap.csv", paired)
        result[label] = {"conditions": conds, "paired_bootstrap": paired,
                         "cold_first_run_s": bench.get("cold_first_run_s"), "warmup_total_s": bench.get("warmup_total_s")}

    um = _load(out / "speed" / "unmerged.json")
    if um:
        summ = []
        for g in GAMMAS:
            rs = [r for r in um["rows"] if r["gamma"] == g]
            mt = [r["merged"]["total_s"] for r in rs]
            ut = [r["unmerged"]["total_s"] for r in rs]
            summ.append({"run": um["run"], "gamma": g, "n": len(rs),
                         "mean_merged_s": _mean(mt), "mean_unmerged_s": _mean(ut),
                         "unmerged_over_merged_time": (_mean(ut) / _mean(mt)) if mt else None,
                         "mean_draft_propose_s_merged": _mean([r["merged"]["time_s"]["draft_propose"] for r in rs]),
                         "mean_draft_propose_s_unmerged": _mean([r["unmerged"]["time_s"]["draft_propose"] for r in rs]),
                         "paired_time_diff": paired_bootstrap_mean_diff(ut, mt, BOOTSTRAP_RESAMPLES, SEED)})
        _write_csv(out / "analysis" / "unmerged_vs_merged.csv", summ)
        result["unmerged_vs_merged"] = summ
    return result


# ----------------------------------------------------------------------------------------------
# Standalone answer quality and deployment break-even
# ----------------------------------------------------------------------------------------------

def analyze_quality(out: Path) -> Dict[str, Any]:
    table, per_prompt = [], {}
    for name in ["target"] + list(DRAFT_NAMES):
        rows = _load_gz(out / "quality" / f"{name}.jsonl.gz")
        if rows is None:
            continue
        pp = defaultdict(list)
        for r in rows:
            pp[r["prompt_id"]].append(r["correct"])
        per_prompt[name] = {k: float(np.mean(v)) for k, v in pp.items()}
        for wl in ("math", "short_familiar", "short_shifted"):
            rs = [r for r in rows if r["workload"] == wl]
            if not rs:
                continue
            rec = {"model": name, "workload": wl, "n": len(rs),
                   "accuracy": _mean([r["correct"] for r in rs]),
                   "accuracy_per_rep": [_mean([r["correct"] for r in rs if r["rep"] == k])
                                        for k in sorted({r["rep"] for r in rs})],
                   "truncated_frac": _mean([r["truncated"] for r in rs]),
                   "mean_tokens": _mean([r["n_tokens"] for r in rs])}
            if wl == "math":
                rec["unextractable_frac"] = _mean([r["unextractable"] for r in rs])
                rec["boxed_frac"] = _mean([float(r["extraction"] == "boxed") for r in rs])
            else:
                rec["format_compliance"] = _mean([r["format_compliant"] for r in rs])
            table.append(rec)
    paired = []
    if "original" in per_prompt:
        for run in RUNS:
            if run in per_prompt:
                keys = sorted(set(per_prompt[run]) & set(per_prompt["original"]))
                paired.append({"draft_a": run, "draft_b": "original", **paired_bootstrap_mean_diff(
                    [per_prompt[run][k] for k in keys], [per_prompt["original"][k] for k in keys],
                    BOOTSTRAP_RESAMPLES, SEED)})
    _write_csv(out / "analysis" / "answer_quality.csv", table)
    _write_csv(out / "analysis" / "answer_quality_paired_bootstrap.csv", paired)
    return {"table": table, "paired_bootstrap_vs_original": paired}


def analyze_break_even(out: Path, distill: Dict[str, Any]) -> List[Dict[str, Any]]:
    bench = _load(out / "speed" / "main.json")
    if bench is None:
        return []
    rows = bench["rows"]
    res = []
    for d in distill.get("runs", []):
        for g in GAMMAS:
            spec_trained = _mean([r["spec"]["total_s"] for r in rows if r["draft"] == d["run"] and r["gamma"] == g])
            spec_orig = _mean([r["spec"]["total_s"] for r in rows if r["draft"] == "original" and r["gamma"] == g])
            tgt = _mean([r["target_only"]["total_s"] for r in rows if r["draft"] == d["run"] and r["gamma"] == g])
            rec = {"run": d["run"], "gamma": g, "upfront_s": d["upfront_total_s"],
                   "mean_request_s_trained_spec": spec_trained, "mean_request_s_original_spec": spec_orig,
                   "mean_request_s_target_only": tgt}
            for ref, val in (("vs_original_draft", spec_orig), ("vs_target_only", tgt)):
                saving = (val - spec_trained) if (val is not None and spec_trained is not None) else None
                rec[f"saving_per_request_s_{ref}"] = saving
                rec[f"requests_to_break_even_{ref}"] = (d["upfront_total_s"] / saving) if saving and saving > 0 else None
            res.append(rec)
    _write_csv(out / "analysis" / "deployment_break_even.csv", res)
    return res


def run_analysis(ctx) -> None:
    out = ctx.out
    (out / "analysis").mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"sanity": _load(out / "sanity.json")}
    summary["distillation"] = analyze_distillation(out)
    summary["alignment"] = analyze_alignment(out, ctx.tok)
    bank_alpha: Dict[str, Dict[str, float]] = defaultdict(dict)
    for r in summary["alignment"].get("by_bank", []):
        if r["range"] == "short_1_64":
            bank_alpha[r["draft"]][r["bank"]] = r["expected_accept"]
    summary["expected_vs_measured_acceptance_inputs"] = bank_alpha
    summary["speed"] = analyze_speed(out, bank_alpha)
    summary["answer_quality"] = analyze_quality(out)
    summary["deployment_break_even"] = analyze_break_even(out, summary["distillation"])
    summary["phase_timings"] = _load(out / "phase_timings.json")
    (out / "analysis" / "task3_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(f"[analysis] wrote {out / 'analysis'}", flush=True)
