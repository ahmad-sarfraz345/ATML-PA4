"""End-to-end orchestrator for ATML PA4 Task 1: Model Compression (Pruning & Quantization)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import transformers
import huggingface_hub

from .calibration import (
    CalibrationArtifacts,
    collect_calibration_artifacts,
    compute_diagonal_fisher_q3_sensitivity,
    measure_calibration_layer_error,
)
from .config import (
    FULL_HELLASWAG_CONDITIONS,
    HELLASWAG_DIAGNOSTIC_COUNT,
    HELLASWAG_FULL_COUNT,
    MODEL_ID,
    PRUNING_SPARSITIES,
    QUANT_BITS_UNIFORM,
    SEED,
    Task1Config,
)
from .data import (
    HELLASWAG_PROMPT_FORMAT,
    load_c4_calibration,
    load_c4_development,
    load_hellaswag,
    load_ppl_windows,
    load_source_revisions,
)
from .evaluation import (
    benchmark_resources,
    evaluate_hellaswag,
    evaluate_perplexity,
    generate_qualitative_continuations,
)
from .model_utils import (
    count_model_parameters,
    enumerate_eligible_projections,
    load_base_model_and_tokenizer,
    restore_layers_state,
    snapshot_layers_state,
)
from .pruning import (
    apply_2to4_wanda_pruning,
    apply_nonuniform_wanda_pruning,
    apply_uniform_pruning,
    compute_sparse_storage_bytes,
    select_p3_rule_on_dev,
)
from .quantization import (
    apply_awq_quantization,
    apply_uniform_quantization,
    select_q3_sensitivity_on_dev,
    solve_q3_milp_allocation,
)
from .stats import (
    compute_correlation_diagnostic,
    paired_bootstrap_hellaswag_diff,
    paired_bootstrap_perplexity_diff,
)


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def collect_environment_info(device: str, revisions_obj: Dict[str, Any]) -> Dict[str, Any]:
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append(
                {
                    "index": i,
                    "name": props.name,
                    "total_memory_bytes": int(props.total_memory),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "huggingface_hub_version": huggingface_hub.__version__,
        "active_device": device,
        "gpus": gpus,
        "seed": SEED,
        "model_id": MODEL_ID,
        "model_dtype": "float16",
        "attn_implementation": "sdpa",
        "hellaswag_prompt_format": HELLASWAG_PROMPT_FORMAT,
        "source_revisions": revisions_obj,
    }


def evaluate_condition(
    cond_name: str,
    category: str,
    model,
    tokenizer,
    cfg: Task1Config,
    wt2_windows: List[Dict[str, Any]],
    c4_windows: List[Dict[str, Any]],
    hs_full: List[Dict[str, Any]],
    hs_diag: List[Dict[str, Any]],
    cal_seqs: List[List[int]],
    dev_seqs: List[List[int]],
    cal_artifacts: Optional[CalibrationArtifacts],
    storage_info: Dict[str, Any],
    compression_meta: Dict[str, Any],
    compression_time_s: float,
    out_dir: Path,
    qualitative_conditions: set,
) -> Dict[str, Any]:
    """Run all required evaluations for one baseline or compressed condition."""
    print(f"\n=== Evaluating condition: {cond_name} ===", flush=True)
    t0 = time.perf_counter()

    wt2_res = evaluate_perplexity(
        model, wt2_windows, device=cfg.device, batch_size=cfg.eval_batch_size_ppl, save_per_window=True
    )
    c4_res = evaluate_perplexity(
        model, c4_windows, device=cfg.device, batch_size=cfg.eval_batch_size_ppl, save_per_window=True
    )

    hs_subset = hs_full if cond_name in FULL_HELLASWAG_CONDITIONS else hs_diag
    hs_res = evaluate_hellaswag(
        model, hs_subset, tokenizer, device=cfg.device, batch_size=cfg.eval_batch_size_hs
    )

    if cal_artifacts is not None and cond_name != "fp16_baseline":
        layer_err = measure_calibration_layer_error(
            model, cal_seqs, cal_artifacts.ref_block_outputs, device=cfg.device, batch_size=cfg.cal_batch_size
        )
    else:
        layer_err = {
            "num_sequences": 32,
            "per_layer_mse": [0.0] * len(model.model.layers),
            "per_layer_rel_l2": [0.0] * len(model.model.layers),
            "mean_layer_rel_l2": 0.0,
            "final_layer_rel_l2": 0.0,
            "final_layer_mse": 0.0,
        }

    res_bench = benchmark_resources(
        model,
        seed_tokens=cal_seqs[0],
        device=cfg.device,
        warmup_reps=cfg.timing_warmup,
        timed_reps=cfg.timing_reps,
    )

    # Save bulky per-window / per-example payloads separately for clean summary JSON
    save_json(out_dir / "ppl_windows" / f"{cond_name}_wt2.json", wt2_res["per_window"])
    save_json(out_dir / "ppl_windows" / f"{cond_name}_c4.json", c4_res["per_window"])
    save_json(out_dir / "hellaswag_scores" / f"{cond_name}.json", hs_res["per_example"])

    if cond_name in qualitative_conditions:
        qual_hs_indices = [0, 1, 2, 10, 25, 50]
        qual_hs = [hs_res["per_example"][i] for i in qual_hs_indices]
        qual_gen = generate_qualitative_continuations(
            model, tokenizer, dev_seqs, device=cfg.device
        )
        save_json(
            out_dir / "qualitative" / f"{cond_name}.json",
            {"condition": cond_name, "hellaswag_cases": qual_hs, "continuations": qual_gen},
        )

    eval_time_s = time.perf_counter() - t0
    summary = {
        "condition": cond_name,
        "category": category,
        "compression_time_s": compression_time_s,
        "eval_time_s": eval_time_s,
        "wikitext2": {k: v for k, v in wt2_res.items() if k != "per_window"},
        "c4_val": {k: v for k, v in c4_res.items() if k != "per_window"},
        "hellaswag": {k: v for k, v in hs_res.items() if k != "per_example"},
        "calibration_layer_error": layer_err,
        "storage": storage_info,
        "runtime_resources": res_bench,
        "compression_meta": compression_meta,
    }
    save_json(out_dir / "conditions" / f"{cond_name}.json", summary)
    print(
        f"[{cond_name}] WT2 PPL={wt2_res['perplexity']:.4f}, C4 PPL={c4_res['perplexity']:.4f}, "
        f"HS(n={hs_res['num_examples']}) acc={hs_res['acc']:.4f} / acc_norm={hs_res['acc_norm']:.4f}, "
        f"Prefill512={res_bench['prefill_512']['mean_ms']:.2f}ms, Decode64={res_bench['decode_64']['mean_ms']:.2f}ms",
        flush=True,
    )
    return summary


def write_summary_csv(path: Path, results: List[Dict[str, Any]], baseline: Dict[str, Any]) -> None:
    """Write a compact machine-readable CSV comparing all conditions with paired deltas."""
    fieldnames = [
        "condition",
        "category",
        "wt2_ppl",
        "wt2_delta_ppl",
        "wt2_mean_nll",
        "c4_ppl",
        "c4_delta_ppl",
        "c4_mean_nll",
        "hs_n",
        "hs_acc",
        "hs_acc_norm",
        "hs_delta_acc_norm",
        "achieved_sparsity",
        "effective_bits_per_eligible_weight",
        "packed_or_sparse_total_bytes",
        "dense_fp16_total_bytes",
        "mean_cal_layer_rel_l2",
        "final_cal_layer_rel_l2",
        "prefill_512_ms",
        "prefill_2048_ms",
        "decode_64_ms",
        "peak_allocated_bytes",
        "compression_time_s",
    ]
    base_wt2 = baseline["wikitext2"]["perplexity"]
    base_c4 = baseline["c4_val"]["perplexity"]

    # Load baseline HellaSwag per-example to compute paired delta on matching N (512 vs 2000)
    base_hs_all = json.loads(
        (path.parent / "hellaswag_scores" / "fp16_baseline.json").read_text(encoding="utf-8")
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            st = r["storage"]
            hs_n = r["hellaswag"]["num_examples"]
            base_acc_norm_sub = sum(x["norm_correct"] for x in base_hs_all[:hs_n]) / hs_n
            packed_bytes = st.get("total_sparse_bytes") or st.get("total_packed_bytes") or st["fp16_unique_bytes"]
            eff_bits = st.get("effective_bits_per_eligible_weight", 16.0)
            sparsity = r["compression_meta"].get("achieved_sparsity", 0.0)
            writer.writerow(
                {
                    "condition": r["condition"],
                    "category": r["category"],
                    "wt2_ppl": round(r["wikitext2"]["perplexity"], 6),
                    "wt2_delta_ppl": round(r["wikitext2"]["perplexity"] - base_wt2, 6),
                    "wt2_mean_nll": round(r["wikitext2"]["mean_nll"], 6),
                    "c4_ppl": round(r["c4_val"]["perplexity"], 6),
                    "c4_delta_ppl": round(r["c4_val"]["perplexity"] - base_c4, 6),
                    "c4_mean_nll": round(r["c4_val"]["mean_nll"], 6),
                    "hs_n": hs_n,
                    "hs_acc": round(r["hellaswag"]["acc"], 6),
                    "hs_acc_norm": round(r["hellaswag"]["acc_norm"], 6),
                    "hs_delta_acc_norm": round(r["hellaswag"]["acc_norm"] - base_acc_norm_sub, 6),
                    "achieved_sparsity": round(sparsity, 6),
                    "effective_bits_per_eligible_weight": round(eff_bits, 6),
                    "packed_or_sparse_total_bytes": int(packed_bytes),
                    "dense_fp16_total_bytes": int(baseline["storage"]["fp16_unique_bytes"]),
                    "mean_cal_layer_rel_l2": round(r["calibration_layer_error"]["mean_layer_rel_l2"], 6),
                    "final_cal_layer_rel_l2": round(r["calibration_layer_error"]["final_layer_rel_l2"], 6),
                    "prefill_512_ms": round(r["runtime_resources"]["prefill_512"]["mean_ms"], 3),
                    "prefill_2048_ms": round(r["runtime_resources"]["prefill_2048"]["mean_ms"], 3),
                    "decode_64_ms": round(r["runtime_resources"]["decode_64"]["mean_ms"], 3),
                    "peak_allocated_bytes": int(r["runtime_resources"]["peak_allocated_bytes"]),
                    "compression_time_s": round(r["compression_time_s"], 3),
                }
            )


def run_all(cfg: Task1Config, zip_path: Optional[Path] = None) -> None:
    set_all_seeds(cfg.seed)
    data_root = Path(cfg.data_root)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    revisions_obj = load_source_revisions(data_root)
    env_info = collect_environment_info(cfg.device, revisions_obj)
    save_json(out_dir / "environment.json", env_info)
    shutil.copy2(data_root / "data" / "local_source_revisions.json", out_dir / "local_source_revisions.json")

    cal_seqs = load_c4_calibration(data_root)
    dev_seqs = load_c4_development(data_root)
    wt2_windows = load_ppl_windows(data_root, "wikitext2")
    c4_windows = load_ppl_windows(data_root, "c4_val")
    hs_full = load_hellaswag(data_root, limit=HELLASWAG_FULL_COUNT)
    hs_diag = hs_full[:HELLASWAG_DIAGNOSTIC_COUNT]

    model_rev = revisions_obj["revisions"].get("model_base")
    model, tokenizer = load_base_model_and_tokenizer(revision=model_rev, device=cfg.device)
    param_stats = count_model_parameters(model)
    save_json(out_dir / "model_verification.json", param_stats)
    print(
        f"Loaded {MODEL_ID} (rev={model_rev}): {param_stats['num_eligible_matrices']} eligible matrices, "
        f"unique_params={param_stats['total_unique_params']:,}, eligible={param_stats['eligible_params']:,}, "
        f"tied_groups={param_stats['tied_parameter_groups']}",
        flush=True,
    )

    # Snapshot clean FP16 Transformer block parameters on CPU
    base_snap = snapshot_layers_state(model)

    qualitative_conditions = {
        "fp16_baseline",
        "p1_mag_50",
        "p2_wanda_50",
        "p3_nonuniform_50",
        "q1_uniform_int4",
        "q2_awq_int4",
        "q3_mixed_int4",
        "q1_uniform_int3",
        "q2_awq_int3",
        "q3_mixed_int3",
    }

    # Save reference HellaSwag prompt texts for the 6 qualitative cases
    qual_hs_prompts = [hs_full[i] for i in (0, 1, 2, 10, 25, 50)]
    save_json(out_dir / "qualitative" / "hellaswag_prompts.json", qual_hs_prompts)

    all_results: List[Dict[str, Any]] = []

    # Step 1: Unchanged FP16 Baseline
    baseline_storage = {
        "storage_format": "dense_fp16_unique",
        "fp16_unique_bytes": param_stats["fp16_unique_bytes"],
        "fp16_eligible_bytes": param_stats["fp16_eligible_bytes"],
        "fp16_excluded_bytes": param_stats["fp16_excluded_bytes"],
        "effective_bits_per_eligible_weight": 16.0,
    }
    baseline_res = evaluate_condition(
        "fp16_baseline",
        "baseline",
        model,
        tokenizer,
        cfg,
        wt2_windows,
        c4_windows,
        hs_full,
        hs_diag,
        cal_seqs,
        dev_seqs,
        cal_artifacts=None,
        storage_info=baseline_storage,
        compression_meta={"achieved_sparsity": 0.0},
        compression_time_s=0.0,
        out_dir=out_dir,
        qualitative_conditions=qualitative_conditions,
    )
    all_results.append(baseline_res)

    # Calibration Pass (Gram matrices, Wanda L2, ShortGPT BI, AWQ scales, Q3/P3 probes)
    print("\n=== Running blockwise calibration pass (128 x 512 C4 sequences) ===", flush=True)
    t_cal0 = time.perf_counter()
    cal_artifacts = collect_calibration_artifacts(
        model, cal_seqs, device=cfg.device, cal_batch_size=cfg.cal_batch_size, alphas=cfg.awq_alphas
    )
    cal_time_s = time.perf_counter() - t_cal0
    print(f"Calibration Gram/AWQ pass finished in {cal_time_s:.2f}s", flush=True)

    print(f"\n=== Computing diagonal Fisher sensitivity ({cfg.fisher_num_seqs} C4 calibration seqs) ===", flush=True)
    t_f0 = time.perf_counter()
    cal_artifacts.fisher_diag_err = compute_diagonal_fisher_q3_sensitivity(
        model,
        cal_seqs,
        awq_scales=cal_artifacts.awq_scales,
        num_seqs=cfg.fisher_num_seqs,
        device=cfg.device,
    )
    fisher_time_s = time.perf_counter() - t_f0
    print(f"Diagonal Fisher pass finished in {fisher_time_s:.2f}s", flush=True)

    save_json(
        out_dir / "calibration_summary.json",
        {
            "calibration_time_s": cal_time_s,
            "fisher_time_s": fisher_time_s,
            "shortgpt_bi_per_layer": cal_artifacts.shortgpt_bi,
            "awq_best_alphas": {str(k): v for k, v in cal_artifacts.awq_best_alphas.items()},
            "q3_rel_mse": {k: {str(b): val for b, val in d.items()} for k, d in cal_artifacts.q3_rel_mse.items()},
            "q3_fisher_err": {
                k: {str(b): val for b, val in d.items()}
                for k, d in cal_artifacts.fisher_diag_err.items()
            },
            "p3_recon_err": {str(sp): d for sp, d in cal_artifacts.p3_recon_err.items()},
        },
    )

    # Step 2: P1 Magnitude Pruning
    for sp in PRUNING_SPARSITIES:
        restore_layers_state(model, base_snap)
        t0 = time.perf_counter()
        pmeta = apply_uniform_pruning(model, sparsity=sp, method="magnitude")
        comp_t = time.perf_counter() - t0
        storage = compute_sparse_storage_bytes(pmeta, param_stats)
        cname = f"p1_mag_{int(round(sp * 100))}"
        res = evaluate_condition(
            cname, "P1_magnitude", model, tokenizer, cfg, wt2_windows, c4_windows,
            hs_full, hs_diag, cal_seqs, dev_seqs, cal_artifacts, storage,
            {k: v for k, v in pmeta.items() if k != "wanda_stats"}, comp_t, out_dir, qualitative_conditions
        )
        all_results.append(res)

    # Step 3: P2 Wanda Pruning
    wanda_stats_saved = None
    target_zeros_by_sparsity: Dict[float, int] = {}
    for sp in PRUNING_SPARSITIES:
        restore_layers_state(model, base_snap)
        t0 = time.perf_counter()
        collect_stats = sp == 0.50
        pmeta = apply_uniform_pruning(
            model, sparsity=sp, method="wanda", wanda_col_l2=cal_artifacts.wanda_col_l2, collect_wanda_stats=collect_stats
        )
        comp_t = cal_time_s + (time.perf_counter() - t0)
        if collect_stats:
            wanda_stats_saved = pmeta["wanda_stats"]
            save_json(out_dir / "wanda_score_distributions.json", wanda_stats_saved)
        target_zeros_by_sparsity[sp] = pmeta["total_zeros"]
        storage = compute_sparse_storage_bytes(pmeta, param_stats)
        cname = f"p2_wanda_{int(round(sp * 100))}"
        res = evaluate_condition(
            cname, "P2_wanda", model, tokenizer, cfg, wt2_windows, c4_windows,
            hs_full, hs_diag, cal_seqs, dev_seqs, cal_artifacts, storage,
            {k: v for k, v in pmeta.items() if k != "wanda_stats"}, comp_t, out_dir, qualitative_conditions
        )
        all_results.append(res)

    # Step 4: P3 Nonuniform Pruning (Dev-selected rule, matched exact zeroed weights)
    assert wanda_stats_saved is not None
    print("\n=== Running P3 dev selection on 32-sequence C4 development manifest ===", flush=True)
    t_p3dev = time.perf_counter()
    p3_dev = select_p3_rule_on_dev(
        model,
        base_snap,
        cal_artifacts,
        wanda_stats_saved,
        dev_seqs,
        target_zeros_by_sparsity,
        device=cfg.device,
        batch_size=cfg.eval_batch_size_ppl,
    )
    p3_dev_time_s = time.perf_counter() - t_p3dev
    p3_dev["dev_selection_time_s"] = p3_dev_time_s
    save_json(out_dir / "p3_dev_selection.json", p3_dev)
    sel_scheme = p3_dev["selected"]["scheme"]
    sel_lam = p3_dev["selected"]["lambda"]
    print(f"Selected P3 rule on dev: scheme={sel_scheme}, lambda={sel_lam}", flush=True)

    for sp in (0.50, 0.75):
        restore_layers_state(model, base_snap)
        t0 = time.perf_counter()
        pmeta = apply_nonuniform_wanda_pruning(
            model,
            cal_artifacts,
            wanda_stats_saved,
            scheme=sel_scheme,
            lam=sel_lam,
            target_sparsity=sp,
            target_total_zeros=target_zeros_by_sparsity[sp],
        )
        comp_t = cal_time_s + p3_dev_time_s + (time.perf_counter() - t0)
        storage = compute_sparse_storage_bytes(pmeta, param_stats)
        cname = f"p3_nonuniform_{int(round(sp * 100))}"
        res = evaluate_condition(
            cname, "P3_nonuniform", model, tokenizer, cfg, wt2_windows, c4_windows,
            hs_full, hs_diag, cal_seqs, dev_seqs, cal_artifacts, storage,
            pmeta, comp_t, out_dir, qualitative_conditions
        )
        all_results.append(res)

    # Step 8: 2:4 Structured Sparsity Diagnostic on 50% Wanda
    restore_layers_state(model, base_snap)
    t0 = time.perf_counter()
    p24_meta = apply_2to4_wanda_pruning(model, cal_artifacts.wanda_col_l2)
    comp_t = cal_time_s + (time.perf_counter() - t0)
    storage_24 = compute_sparse_storage_bytes(p24_meta, param_stats)
    res_24 = evaluate_condition(
        "p2_wanda_50_2to4", "P_2to4_diagnostic", model, tokenizer, cfg, wt2_windows, c4_windows,
        hs_full, hs_diag, cal_seqs, dev_seqs, cal_artifacts, storage_24,
        p24_meta, comp_t, out_dir, qualitative_conditions
    )
    all_results.append(res_24)

    # Step 5: Q1 Uniform PTQ (b in {8, 4, 3})
    for b in QUANT_BITS_UNIFORM:
        restore_layers_state(model, base_snap)
        t0 = time.perf_counter()
        qmeta = apply_uniform_quantization(model, bits=b, param_stats=param_stats)
        comp_t = time.perf_counter() - t0
        cname = f"q1_uniform_int{b}"
        res = evaluate_condition(
            cname, "Q1_uniform_ptq", model, tokenizer, cfg, wt2_windows, c4_windows,
            hs_full, hs_diag, cal_seqs, dev_seqs, cal_artifacts,
            {k: v for k, v in qmeta.items() if k != "per_projection"},
            {"bits": b, "achieved_sparsity": 0.0, "per_projection": qmeta["per_projection"]},
            comp_t, out_dir, qualitative_conditions
        )
        all_results.append(res)

    # Step 6: Q2 Activation-Aware Weight Quantization (AWQ) at b in {8, 4, 3}
    eligible_keys = [info.key for info, _ in enumerate_eligible_projections(model)]
    q2_packed_budgets: Dict[int, int] = {}
    for b in QUANT_BITS_UNIFORM:
        restore_layers_state(model, base_snap)
        t0 = time.perf_counter()
        bit_map = {k: b for k in eligible_keys}
        qmeta = apply_awq_quantization(
            model,
            bit_assignment=bit_map,
            awq_scales_by_bit=cal_artifacts.awq_scales,
            param_stats=param_stats,
            verify_sequences=cal_seqs,
            ref_scale_bit=b,
            device=cfg.device,
        )
        comp_t = cal_time_s + (time.perf_counter() - t0)
        q2_packed_budgets[b] = qmeta["total_packed_bytes"]
        cname = f"q2_awq_int{b}"
        res = evaluate_condition(
            cname, "Q2_awq_ptq", model, tokenizer, cfg, wt2_windows, c4_windows,
            hs_full, hs_diag, cal_seqs, dev_seqs, cal_artifacts,
            {k: v for k, v in qmeta.items() if k not in ("per_projection", "bit_assignment")},
            {
                "bits": b,
                "achieved_sparsity": 0.0,
                "pre_rounding_equivalence": qmeta["pre_rounding_equivalence"],
                "per_projection": qmeta["per_projection"],
            },
            comp_t, out_dir, qualitative_conditions
        )
        all_results.append(res)

    # Step 7: Q3 Mixed-Precision AWQ (Dev-selected sensitivity, exact MILP matched to Q2 INT4 & INT3 bytes)
    print("\n=== Running Q3 dev selection on 32-sequence C4 development manifest ===", flush=True)
    t_q3dev = time.perf_counter()
    q3_dev = select_q3_sensitivity_on_dev(
        model,
        base_snap,
        cal_artifacts,
        param_stats,
        dev_seqs,
        budgets_by_bit={4: q2_packed_budgets[4], 3: q2_packed_budgets[3]},
        device=cfg.device,
        batch_size=cfg.eval_batch_size_ppl,
    )
    q3_dev_time_s = time.perf_counter() - t_q3dev
    q3_dev["dev_selection_time_s"] = q3_dev_time_s
    save_json(out_dir / "q3_dev_selection.json", q3_dev)
    sel_sens_name = q3_dev["selected_sensitivity"]
    sel_sens_table = cal_artifacts.q3_rel_mse if sel_sens_name == "rel_mse" else cal_artifacts.fisher_diag_err
    assert sel_sens_table is not None
    print(f"Selected Q3 sensitivity on dev: {sel_sens_name}", flush=True)

    for ref_bit in (4, 3):
        restore_layers_state(model, base_snap)
        t0 = time.perf_counter()
        alloc = solve_q3_milp_allocation(
            model,
            sel_sens_table,
            target_total_bytes=q2_packed_budgets[ref_bit],
            param_stats=param_stats,
        )
        qmeta = apply_awq_quantization(
            model,
            bit_assignment=alloc["bit_assignment"],
            awq_scales_by_bit=cal_artifacts.awq_scales,
            param_stats=param_stats,
            verify_sequences=cal_seqs,
            ref_scale_bit=ref_bit,
            device=cfg.device,
        )
        assert qmeta["total_packed_bytes"] <= q2_packed_budgets[ref_bit]
        comp_t = cal_time_s + fisher_time_s + q3_dev_time_s + (time.perf_counter() - t0)
        cname = f"q3_mixed_int{ref_bit}"
        res = evaluate_condition(
            cname, "Q3_mixed_precision", model, tokenizer, cfg, wt2_windows, c4_windows,
            hs_full, hs_diag, cal_seqs, dev_seqs, cal_artifacts,
            {k: v for k, v in qmeta.items() if k not in ("per_projection", "bit_assignment")},
            {
                "matched_budget_ref": f"q2_awq_int{ref_bit}",
                "budget_bytes": q2_packed_budgets[ref_bit],
                "sensitivity_used": sel_sens_name,
                "bit_histogram": alloc["bit_histogram"],
                "bit_assignment": alloc["bit_assignment"],
                "achieved_sparsity": 0.0,
                "pre_rounding_equivalence": qmeta["pre_rounding_equivalence"],
                "per_projection": qmeta["per_projection"],
            },
            comp_t, out_dir, qualitative_conditions
        )
        all_results.append(res)

    # Step 9: Paired 95% Bootstrap CIs & Calibration-vs-Test Correlation Diagnostics
    print("\n=== Computing paired 95% bootstrap intervals and diagnostics ===", flush=True)
    comparisons = [
        ("p3_nonuniform_50_vs_p2_wanda_50", "p3_nonuniform_50", "p2_wanda_50"),
        ("p3_nonuniform_75_vs_p2_wanda_75", "p3_nonuniform_75", "p2_wanda_75"),
        ("q3_mixed_int4_vs_q2_awq_int4", "q3_mixed_int4", "q2_awq_int4"),
        ("q3_mixed_int3_vs_q2_awq_int3", "q3_mixed_int3", "q2_awq_int3"),
        ("p2_wanda_50_vs_p1_mag_50", "p2_wanda_50", "p1_mag_50"),
        ("q2_awq_int4_vs_q1_uniform_int4", "q2_awq_int4", "q1_uniform_int4"),
        ("q2_awq_int3_vs_q1_uniform_int3", "q2_awq_int3", "q1_uniform_int3"),
    ]
    bootstrap_results: Dict[str, Any] = {}
    for label, cond_a, cond_b in comparisons:
        wt2_a = json.loads((out_dir / "ppl_windows" / f"{cond_a}_wt2.json").read_text(encoding="utf-8"))
        wt2_b = json.loads((out_dir / "ppl_windows" / f"{cond_b}_wt2.json").read_text(encoding="utf-8"))
        c4_a = json.loads((out_dir / "ppl_windows" / f"{cond_a}_c4.json").read_text(encoding="utf-8"))
        c4_b = json.loads((out_dir / "ppl_windows" / f"{cond_b}_c4.json").read_text(encoding="utf-8"))
        hs_a = json.loads((out_dir / "hellaswag_scores" / f"{cond_a}.json").read_text(encoding="utf-8"))
        hs_b = json.loads((out_dir / "hellaswag_scores" / f"{cond_b}.json").read_text(encoding="utf-8"))

        bootstrap_results[label] = {
            "wikitext2": paired_bootstrap_perplexity_diff(wt2_a, wt2_b, cfg.bootstrap_resamples, cfg.seed),
            "c4_val": paired_bootstrap_perplexity_diff(c4_a, c4_b, cfg.bootstrap_resamples, cfg.seed),
            "hellaswag": paired_bootstrap_hellaswag_diff(hs_a, hs_b, cfg.bootstrap_resamples, cfg.seed),
        }
    save_json(out_dir / "bootstrap_cis.json", bootstrap_results)

    # Diagnostic correlations across compressed conditions (calibration layer error vs held-out metrics)
    comp_only = [r for r in all_results if r["condition"] != "fp16_baseline"]
    cal_errs = [r["calibration_layer_error"]["final_layer_rel_l2"] for r in comp_only]
    wt2_nlls = [r["wikitext2"]["mean_nll"] for r in comp_only]
    c4_nlls = [r["c4_val"]["mean_nll"] for r in comp_only]
    hs_acc_norms = [r["hellaswag"]["acc_norm"] for r in comp_only]
    diagnostics = {
        "final_cal_rel_l2_vs_wt2_nll": compute_correlation_diagnostic(cal_errs, wt2_nlls),
        "final_cal_rel_l2_vs_c4_nll": compute_correlation_diagnostic(cal_errs, c4_nlls),
        "final_cal_rel_l2_vs_hs_acc_norm": compute_correlation_diagnostic(cal_errs, hs_acc_norms),
    }
    save_json(out_dir / "diagnostics.json", diagnostics)

    # Master summary JSON & CSV
    save_json(out_dir / "all_results_summary.json", all_results)
    write_summary_csv(out_dir / "summary_table.csv", all_results, baseline_res)

    if zip_path is not None:
        zip_path = Path(zip_path)
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(out_dir):
                for fn in sorted(files):
                    full = Path(root) / fn
                    zf.write(full, arcname=str(Path("task1") / full.relative_to(out_dir)))
        print(f"\nSaved results archive to {zip_path} ({zip_path.stat().st_size:,} bytes)", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run ATML PA4 Task 1 end-to-end.")
    p.add_argument("--data-root", type=str, required=True, help="Path to prepared atml-pa4-datasets root")
    p.add_argument("--output-dir", type=str, default="results/task1", help="Directory for Task 1 outputs")
    p.add_argument("--zip-path", type=str, default=None, help="Optional output zip path (e.g. task1_results.zip)")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--eval-batch-size-ppl", type=int, default=8)
    p.add_argument("--eval-batch-size-hs", type=int, default=16)
    p.add_argument("--cal-batch-size", type=int, default=4)
    p.add_argument("--fisher-num-seqs", type=int, default=64)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Task1Config(
        data_root=args.data_root,
        output_dir=args.output_dir,
        device=args.device,
        eval_batch_size_ppl=args.eval_batch_size_ppl,
        eval_batch_size_hs=args.eval_batch_size_hs,
        cal_batch_size=args.cal_batch_size,
        fisher_num_seqs=args.fisher_num_seqs,
    )
    run_all(cfg, zip_path=Path(args.zip_path) if args.zip_path else None)


if __name__ == "__main__":
    main()
