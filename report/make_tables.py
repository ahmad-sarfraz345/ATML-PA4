"""Generate every LaTeX table in the PA4 report directly from the saved result files.

Usage (from the repository root or from report/):
    python report/make_tables.py

Reads ../results/task{1,2,3} and writes booktabs tables to report/tables/*.tex, which main.tex
includes with \\input. No number in these tables is typed by hand. The only statistics computed
here (paired bootstrap intervals of HellaSwag changes versus FP16) use seed 6304 and 2,000
resamples over the saved per-example scores, as stated in the captions.
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))
OUT = os.path.join(HERE, "tables")
os.makedirs(OUT, exist_ok=True)
SEED, N_BOOT = 6304, 2000


def load_json(*p):
    with open(os.path.join(RES, *p), encoding="utf-8") as f:
        return json.load(f)


def load_csv(*p):
    with open(os.path.join(RES, *p), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(name, body):
    import re
    body = re.sub(r"(?<![\w\{\-])-(?=\d)", "$-$", body)  # typographic minus for negative numbers
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
        f.write(body)
    print("wrote tables/" + name)


def sci(x):
    if x == 0:
        return "0"
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def ci_str(lo, hi, fmt="{:+.1f}"):
    return "[" + fmt.format(lo) + ", " + fmt.format(hi) + "]"


def paired_boot(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(SEED)
    m = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def gb(x):
    return f"{float(x) / 1e9:.2f}"


# ================================================================================================
# Task 1
# ================================================================================================
T1_LABEL = {
    "fp16_baseline": "FP16 baseline", "p1_mag_25": "P1 magnitude 25\\%", "p1_mag_50": "P1 magnitude 50\\%",
    "p1_mag_75": "P1 magnitude 75\\%", "p2_wanda_25": "P2 Wanda 25\\%", "p2_wanda_50": "P2 Wanda 50\\%",
    "p2_wanda_75": "P2 Wanda 75\\%", "p3_nonuniform_50": "P3 nonuniform 50\\%", "p3_nonuniform_75": "P3 nonuniform 75\\%",
    "p2_wanda_50_2to4": "Wanda 2:4 (50\\%)", "q1_uniform_int8": "Q1 RTN INT8", "q1_uniform_int4": "Q1 RTN INT4",
    "q1_uniform_int3": "Q1 RTN INT3", "q2_awq_int8": "Q2 AWQ INT8", "q2_awq_int4": "Q2 AWQ INT4",
    "q2_awq_int3": "Q2 AWQ INT3", "q3_mixed_int4": "Q3 mixed ($\\le$INT4 bytes)", "q3_mixed_int3": "Q3 mixed ($\\le$INT3 bytes)",
}
T1_ORDER = list(T1_LABEL)


def t1_main():
    rows = {r["condition"]: r for r in load_csv("task1", "summary_table.csv")}
    base = {r["source_row_index"]: r["norm_correct"] for r in load_json("task1", "hellaswag_scores", "fp16_baseline.json")}
    lines = []
    for c in T1_ORDER:
        r = rows[c]
        if c == "fp16_baseline":
            d = "--"
        else:
            recs = load_json("task1", "hellaswag_scores", f"{c}.json")
            m, lo, hi = paired_boot([x["norm_correct"] for x in recs], [base[x["source_row_index"]] for x in recs])
            d = f"{100 * m:+.1f} {ci_str(100 * lo, 100 * hi)}"
        sp = float(r["achieved_sparsity"])
        rep = f"{sp:.2f}" if c.startswith("p") else f"{float(r['effective_bits_per_eligible_weight']):.2f}"
        if c == "fp16_baseline":
            rep = "16.00"
        lines.append(" & ".join([
            T1_LABEL[c], rep, gb(r["packed_or_sparse_total_bytes"]),
            f"{float(r['wt2_ppl']):,.2f}" if float(r["wt2_ppl"]) < 1000 else f"{float(r['wt2_ppl']):.2e}".replace("e+0", "e"),
            f"{float(r['wt2_mean_nll']):.3f}",
            f"{float(r['c4_ppl']):,.2f}" if float(r["c4_ppl"]) < 1000 else f"{float(r['c4_ppl']):.2e}".replace("e+0", "e"),
            f"{float(r['c4_mean_nll']):.3f}",
            r["hs_n"], f"{float(r['hs_acc']):.3f}", f"{float(r['hs_acc_norm']):.3f}", d,
            f"{float(r['final_cal_layer_rel_l2']):.3f}",
        ]) + r" \\")
        if c in ("fp16_baseline", "p3_nonuniform_75", "p2_wanda_50_2to4"):
            lines.append(r"\midrule")
    body = r"""\begin{tabular}{@{}lrrrrrrrrrlr@{}}
\toprule
 & Sparsity / & Stored & \multicolumn{2}{c}{WikiText-2} & \multicolumn{2}{c}{C4 val.} & \multicolumn{4}{c}{HellaSwag (zero-shot)} & Cal. \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-11}
Condition & bits/wt & GB & PPL & NLL & PPL & NLL & $n$ & acc & acc\_n & $\Delta$acc\_n pp [95\% CI] & err. \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t1_main.tex", body)


def t1_boot():
    b = load_json("task1", "bootstrap_cis.json")
    names = [("p3_nonuniform_50_vs_p2_wanda_50", "P3 $-$ P2, 50\\%"), ("p3_nonuniform_75_vs_p2_wanda_75", "P3 $-$ P2, 75\\%"),
             ("q3_mixed_int4_vs_q2_awq_int4", "Q3 $-$ Q2, INT4 bytes"), ("q3_mixed_int3_vs_q2_awq_int3", "Q3 $-$ Q2, INT3 bytes"),
             ("p2_wanda_50_vs_p1_mag_50", "P2 $-$ P1, 50\\%"), ("q2_awq_int4_vs_q1_uniform_int4", "Q2 $-$ Q1, INT4"),
             ("q2_awq_int3_vs_q1_uniform_int3", "Q2 $-$ Q1, INT3")]
    lines = []
    for k, lab in names:
        v = b[k]
        w, c, h = v["wikitext2"], v["c4_val"], v["hellaswag"]
        lines.append(" & ".join([
            lab,
            f"{w['diff_nll_point']:+.4f} {ci_str(*w['diff_nll_ci95'], fmt='{:+.4f}')}",
            f"{c['diff_nll_point']:+.4f} {ci_str(*c['diff_nll_ci95'], fmt='{:+.4f}')}",
            f"{100 * h['diff_acc_norm_point']:+.1f} {ci_str(100 * h['diff_acc_norm_ci95'][0], 100 * h['diff_acc_norm_ci95'][1])}",
            str(h["num_examples"]),
        ]) + r" \\")
        if k == "q3_mixed_int3_vs_q2_awq_int3":
            lines.append(r"\midrule")
    body = r"""\begin{tabular}{@{}lllll@{}}
\toprule
Paired difference & WT-2 $\Delta$NLL [95\% CI] & C4 $\Delta$NLL [95\% CI] & HS $\Delta$acc\_n pp [95\% CI] & HS $n$ \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t1_boot.tex", body)
    head, _, _ = body.partition(r"\midrule" + "\n")
    main_rows = [l for l in lines[:4]]
    write("t1_boot_main.tex", head + "\\midrule\n" + "\n".join(main_rows) + "\n\\bottomrule\n\\end{tabular}\n")


def t1_dev():
    p = load_json("task1", "p3_dev_selection.json")
    q = load_json("task1", "q3_dev_selection.json")
    sch = {"owl_block": "OWL outlier ratio, block", "owl_proj": "OWL outlier ratio, projection",
           "shortgpt_block": "ShortGPT block influence, block", "recon_proj": "Isolated-pruning output error, projection"}
    sel = (p["selected"]["scheme"], p["selected"]["lambda"])
    lines = []
    for c in p["all_candidates"]:
        mark = " $\\star$" if (c["scheme"], c["lambda"]) == sel else ""
        lines.append(" & ".join([sch[c["scheme"]] + mark, f"{c['lambda']:.2f}",
                                 f"{c['by_sparsity']['0.5']['dev_perplexity']:.2f}",
                                 f"{c['by_sparsity']['0.75']['dev_perplexity']:,.1f}",
                                 f"{c['mean_dev_nll_50_75']:.3f}"]) + r" \\")
    body = r"""\begin{tabular}{@{}lrrrr@{}}
\toprule
P3 sensitivity measure, allocation unit & $\lambda$ & Dev PPL 50\% & Dev PPL 75\% & Mean dev NLL \\
\midrule
""" + "\n".join(lines) + "\n\\midrule\n"
    qn = {"rel_mse": "Q3: relative output MSE", "fisher": "Q3: diagonal-Fisher-weighted error"}
    body += r"Q3 sensitivity measure & bits used (INT4 / INT3 budget) & Dev PPL INT4 & Dev PPL INT3 & Mean dev NLL \\" + "\n\\midrule\n"
    for c in q["all_candidates"]:
        mark = " $\\star$" if c["sensitivity_name"] == q["selected_sensitivity"] else ""
        h4, h3 = c["by_budget"]["int4"]["bit_histogram"], c["by_budget"]["int3"]["bit_histogram"]
        hs = "/".join(str(h4[k]) for k in ("2", "3", "4", "8")) + " ; " + "/".join(str(h3[k]) for k in ("2", "3", "4", "8"))
        body += " & ".join([qn[c["sensitivity_name"]] + mark, hs, f"{c['by_budget']['int4']['dev_perplexity']:.2f}",
                            f"{c['by_budget']['int3']['dev_perplexity']:.2f}", f"{c['mean_dev_nll_int4_int3']:.3f}"]) + r" \\" + "\n"
    body += "\\bottomrule\n\\end{tabular}\n"
    write("t1_dev.tex", body)


def t1_resources():
    lines = []
    for c in T1_ORDER:
        d = load_json("task1", "conditions", f"{c}.json")
        rr = d["runtime_resources"]
        lines.append(" & ".join([
            T1_LABEL[c],
            f"{rr['prefill_512']['mean_ms']:.1f} $\\pm$ {rr['prefill_512']['std_ms']:.1f}",
            f"{rr['prefill_2048']['mean_ms']:.1f} $\\pm$ {rr['prefill_2048']['std_ms']:.1f}",
            f"{rr['decode_64']['mean_ms']:,.0f} $\\pm$ {rr['decode_64']['std_ms']:.0f}",
            f"{rr['peak_allocated_bytes'] / 2 ** 30:.3f}",
            f"{d['compression_time_s']:.1f}", f"{d['eval_time_s']:.0f}",
        ]) + r" \\")
    body = r"""\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Condition (dense FP16 execution) & Prefill 512 (ms) & Prefill 2048 (ms) & Decode 64 (ms) & Peak alloc. (GiB) & Compress (s) & Eval (s) \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t1_resources.tex", body)


def t1_qual():
    prompts = load_json("task1", "qualitative", "hellaswag_prompts.json")
    conds = [("fp16_baseline", "FP16"), ("p1_mag_50", "P1 50\\%"), ("p2_wanda_50", "P2 50\\%"), ("p3_nonuniform_50", "P3 50\\%"),
             ("q1_uniform_int3", "Q1 INT3"), ("q2_awq_int3", "Q2 INT3"), ("q3_mixed_int3", "Q3 INT3")]
    data = {c: {h["source_row_index"]: h for h in load_json("task1", "qualitative", f"{c}.json")["hellaswag_cases"]} for c, _ in conds}
    lines = []
    for p in prompts:
        sid = p["source_row_index"]
        cells = []
        for c, _ in conds:
            h = data[c][sid]
            s = f"{h['pred_norm']}"
            cells.append(("\\textbf{" + s + "}") if h["pred_norm"] == p["gold_label"] else s)
        q = p["query"].replace("&", "\\&").replace("%", "\\%")
        q = (q[:62] + "\\ldots") if len(q) > 62 else q
        lines.append(f"{sid} & {q} & {p['gold_label']} & " + " & ".join(cells) + r" \\")
    body = r"""\begin{tabular}{@{}rp{5.2cm}c""" + "c" * len(conds) + r"""@{}}
\toprule
ID & Context (truncated) & Gold & """ + " & ".join(l for _, l in conds) + r""" \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t1_qual.tex", body)


# ================================================================================================
# Task 2
# ================================================================================================
def t2_attention_err():
    A = load_json("task2", "part_a_attention.json")
    ops = [("dense_causal", "Dense"), ("tiled_64x64", "Tiled 64$\\times$64"), ("sdpa_auto", "SDPA auto"), ("sdpa_math", "SDPA math")]
    lines = []
    for dt in ("fp32", "fp16"):
        for op, lab in ops:
            rs = sorted([r for r in A["benchmarks"] if r["operator"] == op and r["dtype"] == dt], key=lambda r: r["L"])
            out = max(r["error_vs_dense_fp32"]["out_max_abs_err"] for r in rs)
            gr = max(max(r["error_vs_dense_fp32"][k] for k in ("grad_q_max_abs_err", "grad_k_max_abs_err", "grad_v_max_abs_err")) for r in rs)
            r8 = [r for r in rs if r["L"] == 8192][0]
            lines.append(" & ".join([dt.upper(), lab, sci(out), sci(gr), f"{r8['forward_only']['mean_ms']:.1f}",
                                     f"{r8['forward_plus_backward']['mean_ms']:.1f}",
                                     f"{r8['forward_only']['peak_allocated_bytes'] / 2 ** 20:,.0f}",
                                     f"{r8['forward_plus_backward']['peak_allocated_bytes'] / 2 ** 20:,.0f}"]) + r" \\")
        if dt == "fp32":
            lines.append(r"\midrule")
    body = r"""\begin{tabular}{@{}llrrrrrr@{}}
\toprule
 & & \multicolumn{2}{c}{Max abs. error vs FP32 dense, all $L$} & \multicolumn{4}{c}{$L = 8192$ (10 timed reps)} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-8}
dtype & Operator & output & $\nabla Q,K,V$ & fwd ms & fwd+bwd ms & fwd MiB & fwd+bwd MiB \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t2_attention_err.tex", body)


MQAR_ROWS = [("dense", "4", "mixed", "Dense, $K{=}4$"), ("dense", "8", "mixed", "Dense, $K{=}8$"), ("dense", "16", "mixed", "Dense, $K{=}16$"),
             ("dense", "16", "near", "Dense, $K{=}16$, near-trained"), ("window", "4", "near", "Window 64, $K{=}4$, near-trained"),
             ("window", "8", "near", "Window 64, $K{=}8$, near-trained"), ("window", "16", "near", "Window 64, $K{=}16$, near-trained"),
             ("window", "16", "mixed", "Window 64, $K{=}16$, mixed-trained"), ("linear_elu", "4", "mixed", "Linear ELU+1, $K{=}4$"),
             ("linear_elu", "8", "mixed", "Linear ELU+1, $K{=}8$"), ("linear_elu", "16", "mixed", "Linear ELU+1, $K{=}16$"),
             ("local_dilated", "4", "mixed", "Local+dilated, $K{=}4$"), ("local_dilated", "16", "mixed", "Local+dilated, $K{=}16$"),
             ("gated_linear", "16", "mixed", "B3 gated linear, $K{=}16$")]


def t2_mqar():
    rows = load_csv("task2", "part_b_summary.csv")
    B = load_json("task2", "part_b_mqar.json")
    th = B["theoretical_costs_t256"]
    access = {"dense": f"{th['dense']['total_attention_pairs_per_layer']:,}", "window": f"{th['window_64']['total_attention_pairs_per_layer']:,}",
              "local_dilated": f"{th['local_dilated']['total_attention_pairs_per_layer']:,}", "linear_elu": "state",
              "gated_linear": "state"}
    lines = []
    for mode, K, reg, lab in MQAR_ROWS:
        rs = [r for r in rows if r["attn_mode"] == mode and r["K"] == K and r["train_regime"] == reg]
        f = lambda c: f"{100 * np.mean([float(r[c]) for r in rs]):.1f} $\\pm$ {100 * np.std([float(r[c]) for r in rs]):.1f}"
        seeds = "/".join(f"{100 * float(r['mixed_acc']):.0f}" for r in rs)
        lines.append(" & ".join([lab, f("near_acc"), f("far_acc"), f("mixed_acc"), seeds, f"{100 / int(K):.1f}", access[mode],
                                 f"{np.mean([float(r['train_time_s']) for r in rs]):.0f}"]) + r" \\")
        if mode == "dense" and K == "16" and reg == "mixed":
            iso = [r for r in B["runs"] if r["attn_mode"] == "dense" and r["K"] == 16 and r["train_regime"] == "mixed"]
            g = lambda reg_: f"{100 * np.mean([r['isolation_window_test']['by_regime'][reg_]['accuracy'] for r in iso]):.1f} $\\pm$ {100 * np.std([r['isolation_window_test']['by_regime'][reg_]['accuracy'] for r in iso]):.1f}"
            seeds_i = "/".join(f"{100 * r['isolation_window_test']['by_regime']['mixed']['accuracy']:.0f}" for r in iso)
            lines.append(" & ".join(["\\quad + W=64 mask at test only", g("near"), g("far"), g("mixed"), seeds_i, "6.2",
                                     access["window"], "--"]) + r" \\")
    body = r"""\begin{tabular}{@{}lrrrlrrr@{}}
\toprule
Model (training regime) & Near & Far & Mixed & Mixed by seed & $1/K$ & Pairs/layer & Train s \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t2_mqar.tex", body)


def t2_sweep():
    B = load_json("task2", "part_b_mqar.json")
    modes = [("dense", "Dense (SDPA, causal)"), ("window", "Window 64 (dense bool mask)"), ("local_dilated", "Local+dilated (dense bool mask)"),
             ("linear_elu_cumsum", "Linear ELU+1, parallel cumsum"), ("linear_elu_chunked", "Linear ELU+1, chunked scan"),
             ("gated_linear", "B3 gated linear, chunked scan")]
    lines = []
    for m, lab in modes:
        cells = [lab]
        for T in (256, 1024, 4096, 8192):
            r = [s for s in B["inference_sweep"] if s["mode"] == m and s["T"] == T][0]
            cells.append(f"{r['mean_ms']:.1f}" if r["status"] == "ok" else r["status"])
            cells.append(f"{r['peak_allocated_bytes'] / 2 ** 20:,.0f}" if r["status"] == "ok" else "--")
        lines.append(" & ".join(cells) + r" \\")
    th = B["theoretical_costs_t256"]
    body = r"""\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
 & \multicolumn{2}{c}{$T=256$} & \multicolumn{2}{c}{$T=1024$} & \multicolumn{2}{c}{$T=4096$} & \multicolumn{2}{c}{$T=8192$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Attention operator (forward only) & ms & MiB & ms & MiB & ms & MiB & ms & MiB \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t2_sweep.tex", body)
    body2 = r"""\begin{tabular}{@{}lrr@{}}
\toprule
Mechanism at $T=256$ & Attended pairs per layer & Persistent state bytes per layer (FP32) \\
\midrule
""" + f"Dense causal & {th['dense']['total_attention_pairs_per_layer']:,} & {th['dense']['kv_cache_state_bytes_per_layer_fp32']:,} (KV cache) \\\\\n" \
        + f"Sliding window $W=64$ & {th['window_64']['total_attention_pairs_per_layer']:,} & {th['window_64']['kv_cache_state_bytes_per_layer_fp32']:,} (64-token KV buffer) \\\\\n" \
        + f"Local + dilated (2+2 heads) & {th['local_dilated']['total_attention_pairs_per_layer']:,} & {th['local_dilated']['kv_cache_state_bytes_per_layer_fp32']:,} (KV cache; dilated heads reach back 252) \\\\\n" \
        + f"Linear ELU+1 & -- & {th['linear_elu']['recurrent_state_bytes_per_layer_fp32']:,} (recurrent $S,z$); training cumsum tensor {th['linear_elu']['parallel_cumsum_tensor_bytes_per_layer_fp32']:,} \\\\\n" \
        + f"B3 gated linear & -- & {th['gated_linear']['recurrent_state_bytes_per_layer_fp32']:,} (identical to ELU+1) \\\\\n" \
        + "\\bottomrule\n\\end{tabular}\n"
    write("t2_theory.tex", body2)


KV = [("fp16_full", "FP16 full cache (reference)"), ("c2_sink_recent", "C2 sink+recent eviction"),
      ("c2_question_aware", "C2 question-aware eviction"), ("c3_tokenwise_int4", "C3 token-wise INT4"),
      ("c3_kivi_int4", "C3 channel-K/token-V INT4"), ("c4_hybrid_int2_fp16", "C4 hybrid FP16 + INT2")]


def t2_kv():
    P = load_json("task2", "part_c_kv_memory.json")
    S = P["policy_summaries"]
    R = P["per_policy_records"]
    lines = []
    for k, lab in KV:
        s = S[k]
        ev = "--" if s["mean_evidence_retained_frac"] is None or k == "fp16_full" else f"{100 * s['mean_evidence_retained_frac']:.1f}"
        kerr = "--" if k in ("fp16_full",) or s["mean_k_recon_rel_l2"] == 0 else f"{s['mean_k_recon_rel_l2']:.3f}"
        verr = "--" if k in ("fp16_full",) or s["mean_v_recon_rel_l2"] == 0 else f"{s['mean_v_recon_rel_l2']:.3f}"
        sc = np.mean([(r.get("importance_scoring_s") or 0) + (r.get("compress_time_s") or 0) for r in R[k]]) * 1000
        lines.append(" & ".join([
            lab, f"{100 * s['unconditional_accuracy']:.1f}", f"{s['mean_ref_answer_nll']:.4f}", f"{s['mean_post_prefill_kl']:.4f}",
            ev, kerr, verr, f"{s['mean_realized_pre_bytes'] / 2 ** 20:.1f}", f"{100 * s['mean_realized_frac_of_fp16']:.1f}",
            f"{s['mean_total_live_cache_bytes'] / 2 ** 20:.1f}", f"{sc:.0f}", f"{1000 * s['mean_decode_s']:.0f}",
            f"{s['max_peak_allocated_bytes'] / 2 ** 30:.2f}"]) + r" \\")
    body = r"""\begin{tabular}{@{}lrrrrrrrrrrrr@{}}
\toprule
 & Exact & Ref.-ans. & Post-prefill & Evid. & $K$ & $V$ & Packed & \% of & Live & Score+ & Decode & Peak \\
Cache policy (matched INT4 bytes) & match \% & NLL & KL & kept \% & err. & err. & MiB & FP16 & MiB & pack ms & ms & GiB \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t2_kv.tex", body)


def t2_kv_micro():
    M = load_json("task2", "part_c_kv_memory.json")["c5_packed_microbenchmarks"]
    lines = []
    for B_ in (1, 8):
        for L_ in (2048, 4096):
            g = {m["config"]: m for m in M if m["B"] == B_ and m["L"] == L_}
            f = g["fp16_reference"]
            cells = [f"{B_}", f"{L_}", f"{f['serialized_bytes_28_layers'] / 2 ** 20:.0f}", f"{f['decode_step_with_unpack_ms']:.2f}"]
            for c in ("tokenwise_int4", "kivi_int4", "kivi_int2"):
                m = g[c]
                cells += [f"{m['serialized_bytes_28_layers'] / 2 ** 20:.0f}", f"{m['pack_ms']:.2f}", f"{m['unpack_ms']:.2f}",
                          f"{m['decode_step_with_unpack_ms']:.2f}"]
            lines.append(" & ".join(cells) + r" \\")
    body = r"""\begin{tabular}{@{}rr|rr|rrrr|rrrr|rrrr@{}}
\toprule
 & & \multicolumn{2}{c|}{FP16} & \multicolumn{4}{c|}{Token-wise INT4} & \multicolumn{4}{c|}{Channel-K/token-V INT4} & \multicolumn{4}{c}{Channel-K/token-V INT2} \\
$B$ & $L$ & MiB & step & MiB & pack & unpack & step & MiB & pack & unpack & step & MiB & pack & unpack & step \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t2_kv_micro.tex", body)


def t2_kv_history():
    runs = [("task2_run1_kivibug_b3bias5", "Run 1: zero-point clamped to $[0, 2^b-1]$"),
            ("task2_run2_minoffset_b3bias10", "Run 2: min-anchored offset $\\hat x = s q + \\min$"),
            ("task2", "Final: unclamped integer zero-point + scale floor")]
    lines = []
    for d, lab in runs:
        rows = {r["policy"]: r for r in load_csv(d, "part_c_summary.csv")}
        cells = [lab]
        for p in ("c3_tokenwise_int4", "c3_kivi_int4", "c4_hybrid_int2_fp16"):
            cells += [f"{100 * float(rows[p]['unconditional_accuracy']):.1f}", f"{float(rows[p]['mean_k_recon_rel_l2']):.3f}"]
        lines.append(" & ".join(cells) + r" \\")
    body = r"""\begin{tabular}{@{}lrrrrrr@{}}
\toprule
 & \multicolumn{2}{c}{Token-wise INT4} & \multicolumn{2}{c}{Channel-K/token-V INT4} & \multicolumn{2}{c}{Hybrid FP16+INT2} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
KV quantizer zero-point convention & acc. \% & $K$ err. & acc. \% & $K$ err. & acc. \% & $K$ err. \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t2_kv_history.tex", body)


def t2_b3_history():
    lines = []
    b2 = load_json("task2_run0_b3bias2", "part_b_gated_linear.json")
    for d, bias in (("task2_run0_b3bias2", "2.0"), ("task2_run1_kivibug_b3bias5", "5.0"), ("task2", "10.0")):
        if d == "task2_run0_b3bias2":
            rows = b2["runs"]
        else:
            rows = [r for r in load_csv(d, "part_b_summary.csv") if r["attn_mode"] == "gated_linear"]
        lines.append(" & ".join([f"Forget-gate bias {bias} ($\\sigma = {1 / (1 + np.exp(-float(bias))):.5f}$)",
                                 "/".join(f"{100 * float(r['near_acc']):.1f}" for r in rows),
                                 "/".join(f"{100 * float(r['far_acc']):.1f}" for r in rows),
                                 "/".join(f"{100 * float(r['mixed_acc']):.1f}" for r in rows)]) + r" \\")
    body = r"""\begin{tabular}{@{}llll@{}}
\toprule
B3 initialisation (seeds 6304/6305/6306) & Near \% & Far \% & Mixed \% \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t2_b3_history.tex", body)


# ================================================================================================
# Task 3
# ================================================================================================
DR = [("original", "Original 0.5B"), ("off_policy_s6304", "Off-policy s6304"), ("off_policy_s6305", "Off-policy s6305"),
      ("on_policy_s6304", "On-policy s6304"), ("on_policy_s6305", "On-policy s6305")]


def t3_spec():
    cond = load_csv("task3", "analysis", "speed_main_conditions.csv")
    lines = []
    for g in ("2", "4"):
        for d, lab in DR:
            r = [x for x in cond if x["draft"] == d and x["gamma"] == g][0]
            ci = json.loads(r["measured_S_per_prompt_mean_ci"])
            lines.append(" & ".join([
                f"{g}", lab, f"{float(r['accepted_per_examined']):.3f}", f"{float(r['accepted_per_proposed']):.3f}",
                f"{float(r['mean_accepted_prefix_per_verification']):.2f}", f"{float(r['target_passes_per_output_token']):.3f}",
                f"{float(r['draft_passes_per_output_token']):.2f}", f"{float(r['mean_spec_tokens_per_s']):.1f}",
                f"{ci['mean']:.3f} [{ci['ci95'][0]:.3f}, {ci['ci95'][1]:.3f}]", f"{float(r['S_hat_alpha_trajectory']):.3f}",
                f"{float(r['c']):.3f}", f"{float(r['v_gamma']):.3f}", f"{float(r['break_even_alpha']):.3f}"]) + r" \\")
        if g == "2":
            lines.append(r"\midrule")
    body = r"""\begin{tabular}{@{}clrrrrrrlrrrr@{}}
\toprule
$\gamma$ & Draft & Acc./ & Acc./ & Prefix/ & Target & Draft & Spec. & Measured $S$ & $\hat S$ & $c$ & $v_\gamma$ & Break- \\
 & & exam. & prop. & verif. & pass/tok & pass/tok & tok/s & [95\% CI] & & & & even $\alpha$ \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t3_spec.tex", body)


def t3_align():
    by = load_csv("task3", "analysis", "alignment_by_bank.csv")
    lines = []
    for d, lab in DR:
        def get(bank, rng, col):
            return float([r for r in by if r["draft"] == d and r["bank"] == bank and r["range"] == rng][0][col])
        cells = [lab]
        for col in ("forward_kl", "reverse_kl", "tv", "greedy_agree", "expected_accept"):
            cells.append(f"{get('teacher', 'short_1_64', col):.3f}")
        cells.append(f"{get('teacher', 'long_65_192', 'expected_accept'):.3f}")
        cells.append(f"{get('exact_spec_original_gamma4', 'short_1_64', 'expected_accept'):.3f}")
        cells.append(f"{get('original_draft', 'short_1_64', 'expected_accept'):.3f}")
        own = {"off_policy_s6304": "student_off_policy_s6304", "off_policy_s6305": "student_off_policy_s6305",
               "on_policy_s6304": "student_on_policy_s6304", "on_policy_s6305": "student_on_policy_s6305"}.get(d)
        cells.append(f"{get(own, 'short_1_64', 'expected_accept'):.3f}" if own else "--")
        lines.append(" & ".join(cells) + r" \\")
    body = r"""\begin{tabular}{@{}lrrrrrrrrr@{}}
\toprule
 & \multicolumn{6}{c}{Teacher bank} & Exact spec. & Orig. draft & Own \\
\cmidrule(lr){2-7}
 & \multicolumn{5}{c}{positions 1--64} & 65--192 & 1--64 & 1--64 & rollouts \\
\cmidrule(lr){2-6}
Draft & FKL & RKL & TV & Greedy & $1-$TV & $1-$TV & $1-$TV & $1-$TV & $1-$TV \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t3_align.tex", body)


def t3_cost_quality():
    ds = {r["run"]: r for r in load_csv("task3", "analysis", "distillation_summary.csv")}
    aq = load_csv("task3", "analysis", "answer_quality.csv")
    be = load_csv("task3", "analysis", "deployment_break_even.csv")
    lines = []
    for d, lab in [("target", "Target 1.5B (reference)")] + DR:
        q = {r["workload"]: r for r in aq if r["model"] == d}
        if d in ds:
            s = ds[d]
            gen = float(s["teacher_pool_generation_s"]) + float(s["student_rollout_s"])
            cost = [s["n_updates"], s["n_skipped_updates"], f"{gen:,.0f}", f"{float(s['teacher_scoring_s']):.0f}",
                    f"{float(s['student_fwd_bwd_update_s']):.0f}", f"{float(s['upfront_total_s']):,.0f}", f"{float(s['final10_mean_loss']):.3f}"]
            b4 = [r for r in be if r["run"] == d and r["gamma"] == "4"][0]
            bev = b4["requests_to_break_even_vs_original_draft"]
            bev = f"{float(bev):,.0f}" if bev else "never"
        else:
            cost = ["--"] * 7
            bev = "--"
        lines.append(" & ".join([lab] + cost + [
            f"{100 * float(q['math']['accuracy']):.1f}", f"{100 * float(q['math']['truncated_frac']):.0f}",
            f"{100 * float(q['short_familiar']['accuracy']):.1f}", f"{100 * float(q['short_shifted']['accuracy']):.1f}", bev]) + r" \\")
        if d == "target":
            lines.append(r"\midrule")
    body = r"""\begin{tabular}{@{}lrrrrrrrrrrrr@{}}
\toprule
 & \multicolumn{7}{c}{Distillation cost (40,000 teacher-scored tokens)} & \multicolumn{4}{c}{Standalone accuracy (T=1, 2 reps)} & Requests to \\
\cmidrule(lr){2-8}\cmidrule(lr){9-12}
Model & Upd. & Skip & Gen. s & Score s & Train s & Total s & Final KL & Math \% & Trunc \% & Famil. \% & Shift. \% & break even \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t3_cost_quality.tex", body)


def t3_chi2():
    s = load_json("task3", "sanity.json")
    t = s["toy_markov_chi_square"]
    e, n = t["exact_sampler"], t["negative_control_residual_replaced_by_p"]
    rows = []
    for i, (re_, rn) in enumerate(zip(e["table"], n["table"])):
        rows.append((''.join(str(x) for x in re_["sequence"]), re_["exact_prob"], re_["empirical_freq"], rn["empirical_freq"]))
    half = (len(rows) + 1) // 2
    lines = []
    for i in range(half):
        a = rows[i]
        b = rows[i + half] if i + half < len(rows) else None
        cells = [a[0], f"{a[1]:.3f}", f"{a[2]:.4f}", f"{a[3]:.4f}"]
        cells += [b[0], f"{b[1]:.3f}", f"{b[2]:.4f}", f"{b[3]:.4f}"] if b else ["", "", "", ""]
        lines.append(" & ".join(cells) + r" \\")
    body = r"""\begin{tabular}{@{}crrr|crrr@{}}
\toprule
Seq. & $p(x_{1:3})$ & Exact & Neg. ctrl. & Seq. & $p(x_{1:3})$ & Exact & Neg. ctrl. \\
\midrule
""" + "\n".join(lines) + r"""
\midrule
\multicolumn{8}{@{}l}{Exact sampler: $\chi^2 = """ + f"{e['chi2_statistic']:.2f}" + r"""$, dof $=""" + f"{e['dof']}" + r"""$, $p = """ + f"{e['p_value']:.3f}" + r"""$ (not rejected). Negative control: $\chi^2 = """ + f"{n['chi2_statistic']:,.0f}" + r"""$, $p < 10^{-300}$ (rejected).} \\
\bottomrule
\end{tabular}
"""
    write("t3_chi2.tex", body)


def t3_disagree():
    s = load_json("task3", "analysis", "task3_summary.json")["alignment"]["aligned_disagreements"]

    def esc(x):
        x = x.replace("\\", "\\textbackslash{}").replace("\n", "\\textbackslash n ").replace("_", "\\_").replace("&", "\\&")
        x = x.replace("%", "\\%").replace("$", "\\$").replace("#", "\\#").replace("{", "\\{").replace("}", "\\}")
        x = x.replace("\\textbackslash\\{\\}", "\\textbackslash{}").replace("<|im\\_end|>", "\\textless im\\_end\\textgreater")
        x = x.replace("*", "*").replace("^", "\\^{}").replace("~", "\\~{}")
        return x
    lines = []
    for a in s[:8]:
        tail = a["prefix_tail_text"][-48:]
        cells = [esc(a["prompt_id"]) + f"@{a['position']}", "\\texttt{" + esc(tail) + "}", "\\texttt{" + esc(repr(a["target_top1"])[1:-1]) + "}"]
        for d, _ in DR:
            v = a[d]
            cells.append(f"{v['tv']:.2f}")
        lines.append(" & ".join(cells) + r" \\")
    body = r"""\begin{tabular}{@{}lp{5.4cm}lrrrrr@{}}
\toprule
Prompt@pos. & Prefix tail (teacher bank) & Target top-1 & Orig. & Off 04 & Off 05 & On 04 & On 05 \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t3_disagree.tex", body)


def t3_eos_ignore():
    cond = load_csv("task3", "analysis", "speed_eos_ignore_conditions.csv")
    lines = []
    for g in ("2", "4"):
        for d, lab in DR:
            r = [x for x in cond if x["draft"] == d and x["gamma"] == g][0]
            ci = json.loads(r["measured_S_per_prompt_mean_ci"])
            lines.append(" & ".join([g, lab, f"{float(r['accepted_per_examined']):.3f}", f"{float(r['target_passes_per_output_token']):.3f}",
                                     f"{float(r['mean_spec_tokens_per_s']):.1f}", f"{float(r['mean_target_tokens_per_s']):.1f}",
                                     f"{ci['mean']:.3f} [{ci['ci95'][0]:.3f}, {ci['ci95'][1]:.3f}]", f"{float(r['S_hat_alpha_trajectory']):.3f}"]) + r" \\")
        if g == "2":
            lines.append(r"\midrule")
    body = r"""\begin{tabular}{@{}clrrrrlr@{}}
\toprule
$\gamma$ & Draft & Acc./exam. & Target pass/tok & Spec. tok/s & Target tok/s & Measured $S$ [95\% CI] & $\hat S$ \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    write("t3_eos_ignore.tex", body)


if __name__ == "__main__":
    t1_main()
    t1_boot()
    t1_dev()
    t1_resources()
    t1_qual()
    t2_attention_err()
    t2_mqar()
    t2_sweep()
    t2_kv()
    t2_kv_micro()
    t2_kv_history()
    t2_b3_history()
    t3_spec()
    t3_align()
    t3_cost_quality()
    t3_chi2()
    t3_disagree()
    t3_eos_ignore()
