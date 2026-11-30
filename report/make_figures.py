"""Build every figure used in the PA4 report from the saved result files.

Usage (from the repository root or from report/):
    python report/make_figures.py

Reads only ../results/task{1,2,3} (paths relative to this file) and writes vector PDFs to
report/figures/. Every plotted number comes from a saved result file; the only derived
statistics computed here are paired bootstrap intervals over saved per-example results
(seed 6304, 2,000 resamples), which are stated in the figure captions.

Figures are drawn at their final printed width (NeurIPS text width = 5.5 in) so that the
8 pt font size is the size that appears on the page.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

TEXTW = 5.5  # inches, NeurIPS \textwidth
SEED = 6304
N_BOOT = 2000

# Categorical palette (fixed order, never cycled). Slots 1-3 are the all-pairs-safe subset.
C1, C2, C3, C4, C5, C6, C7, C8 = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)
INK = "#191919"
INK2 = "#666666"
GRID = "#d9d9d9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "lines.linewidth": 1.4,
    "lines.markersize": 4.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


def load_json(*parts):
    with open(os.path.join(RES, *parts), encoding="utf-8") as f:
        return json.load(f)


def load_jsonl_gz(*parts):
    with gzip.open(os.path.join(RES, *parts), "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_csv(*parts):
    with open(os.path.join(RES, *parts), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", os.path.relpath(path, HERE))


def panel_label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, ha="right", va="bottom", fontweight="bold", fontsize=8.5)


def paired_boot_ci(a, b, seed=SEED, n=N_BOOT):
    """95% percentile CI of mean(a - b) over paired examples."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(axis=1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


# ----------------------------------------------------------------------------------------------
# Task 1
# ----------------------------------------------------------------------------------------------
T1_ORDER = [
    "fp16_baseline", "p1_mag_25", "p1_mag_50", "p1_mag_75", "p2_wanda_25", "p2_wanda_50", "p2_wanda_75",
    "p3_nonuniform_50", "p3_nonuniform_75", "p2_wanda_50_2to4", "q1_uniform_int8", "q1_uniform_int4",
    "q1_uniform_int3", "q2_awq_int8", "q2_awq_int4", "q2_awq_int3", "q3_mixed_int4", "q3_mixed_int3",
]
FAMILY_STYLE = {  # colour = allocation rule class, marker = pruning (o) vs quantisation (s)
    "P1": dict(color=C1, marker="o", label="P1 magnitude"),
    "P2": dict(color=C2, marker="o", label="P2 Wanda"),
    "P3": dict(color=C3, marker="o", label="P3 nonuniform Wanda"),
    "Q1": dict(color=C1, marker="s", label="Q1 uniform RTN"),
    "Q2": dict(color=C2, marker="s", label="Q2 AWQ-style"),
    "Q3": dict(color=C3, marker="s", label="Q3 mixed precision"),
}


def t1_family(c):
    return {"p1": "P1", "p2": "P2", "p3": "P3", "q1": "Q1", "q2": "Q2", "q3": "Q3"}.get(c[:2])


def t1_rows():
    rows = {r["condition"]: r for r in load_csv("task1", "summary_table.csv")}
    return rows


def t1_hs_delta():
    """Paired change in HellaSwag acc_norm vs FP16 on the same IDs (bootstrap 95% CI)."""
    base = {r["source_row_index"]: r["norm_correct"] for r in load_json("task1", "hellaswag_scores", "fp16_baseline.json")}
    out = {}
    for c in T1_ORDER[1:]:
        recs = load_json("task1", "hellaswag_scores", f"{c}.json")
        a = [r["norm_correct"] for r in recs]
        b = [base[r["source_row_index"]] for r in recs]
        out[c] = (*paired_boot_ci(a, b), len(recs))
    return out


def fig_t1_tradeoff():
    rows = t1_rows()
    hs = t1_hs_delta()
    fp = rows["fp16_baseline"]
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 1.8), gridspec_kw=dict(wspace=0.52))

    # (a) pruning: WikiText-2 perplexity vs eligible-weight sparsity
    ax = axes[0]
    for fam, conds in (("P1", ["p1_mag_25", "p1_mag_50", "p1_mag_75"]),
                       ("P2", ["p2_wanda_25", "p2_wanda_50", "p2_wanda_75"]),
                       ("P3", ["p3_nonuniform_50", "p3_nonuniform_75"])):
        st = FAMILY_STYLE[fam]
        x = [0.0] + [float(rows[c]["achieved_sparsity"]) for c in conds]
        y = [float(fp["wt2_ppl"])] + [float(rows[c]["wt2_ppl"]) for c in conds]
        if fam == "P3":
            x, y = x[1:], y[1:]
        ax.plot(x, y, color=st["color"], marker=st["marker"], label=fam)
    r = rows["p2_wanda_50_2to4"]
    ax.plot([0.5], [float(r["wt2_ppl"])], linestyle="none", marker="D", color=INK, markersize=4.5, label="2:4 Wanda")
    ax.set_yscale("log")
    ax.set_xlabel("Eligible-weight sparsity")
    ax.set_ylabel("WikiText-2 perplexity (log)")
    ax.set_xticks([0, 0.25, 0.5, 0.75])
    ax.legend(loc="upper left", handlelength=1.6, borderaxespad=0.1)
    panel_label(ax, "(a)")

    # (b) quantisation: perplexity vs total packed bytes
    ax = axes[1]
    for fam, conds in (("Q1", ["q1_uniform_int3", "q1_uniform_int4", "q1_uniform_int8"]),
                       ("Q2", ["q2_awq_int3", "q2_awq_int4", "q2_awq_int8"]),
                       ("Q3", ["q3_mixed_int3", "q3_mixed_int4"])):
        st = FAMILY_STYLE[fam]
        x = [float(rows[c]["packed_or_sparse_total_bytes"]) / 1e9 for c in conds]
        y = [float(rows[c]["wt2_ppl"]) for c in conds]
        ax.plot(x, y, color=st["color"], marker=st["marker"], label=fam,
                linestyle="--" if fam == "Q3" else "-")
    ax.axhline(float(fp["wt2_ppl"]), color=INK2, linewidth=0.9, linestyle=":")
    ax.text(1.5, float(fp["wt2_ppl"]) - 0.6, "FP16 3.09 GB", color=INK2, fontsize=7, ha="center", va="top")
    for c, lab, off in (("q1_uniform_int3", "3-bit", (5, -2)), ("q1_uniform_int4", "4-bit", (5, 2)),
                        ("q1_uniform_int8", "8-bit", (-8, 5))):
        ax.annotate(lab, (float(rows[c]["packed_or_sparse_total_bytes"]) / 1e9, float(rows[c]["wt2_ppl"])),
                    textcoords="offset points", xytext=off, fontsize=7, color=INK2)
    ax.set_xlabel("Total packed bytes (GB)")
    ax.set_ylabel("WikiText-2 perplexity")
    ax.set_xlim(0.9, 1.95)
    ax.set_ylim(12, 43)
    ax.legend(loc="upper right", handlelength=1.6, borderaxespad=0.1)
    panel_label(ax, "(b)")

    # (c) paired HellaSwag acc_norm change vs held-out perplexity, all compressed conditions
    ax = axes[2]
    for c in T1_ORDER[1:]:
        fam = t1_family(c)
        st = dict(color=INK, marker="D") if c == "p2_wanda_50_2to4" else FAMILY_STYLE[fam]
        m, lo, hi, n = hs[c]
        ax.errorbar(float(rows[c]["wt2_ppl"]), 100 * m, yerr=[[100 * (m - lo)], [100 * (hi - m)]], color=st["color"],
                    marker=st["marker"], markersize=4 if n == 2000 else 3.4, mfc=st["color"] if n == 2000 else "white",
                    elinewidth=0.8, capsize=0, linestyle="none")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("WikiText-2 perplexity (log)")
    ax.set_ylabel(r"$\Delta$ HellaSwag acc_norm (pp)")
    ax.set_xlim(8, 3e8)
    ax.set_xticks([1e1, 1e3, 1e5, 1e7])
    ax.set_ylim(-34, 4)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=INK2, marker="o", linestyle="none", label="prune"),
         Line2D([], [], color=INK2, marker="s", linestyle="none", label="quant."),
         Line2D([], [], color=INK2, marker="o", mfc="white", linestyle="none", label="512 IDs")]
    ax.legend(handles=h, loc="upper right", bbox_to_anchor=(1.0, 0.9), fontsize=6.8, handlelength=0.8,
              handletextpad=0.3, borderaxespad=0.1, labelspacing=0.25)
    panel_label(ax, "(c)")
    save(fig, "t1_tradeoff.pdf")


def fig_t1_allocation():
    cal = load_json("task1", "calibration_summary.json")
    p50 = load_json("task1", "conditions", "p3_nonuniform_50.json")["compression_meta"]
    p75 = load_json("task1", "conditions", "p3_nonuniform_75.json")["compression_meta"]
    q4 = load_json("task1", "conditions", "q3_mixed_int4.json")["compression_meta"]["bit_assignment"]
    q3 = load_json("task1", "conditions", "q3_mixed_int3.json")["compression_meta"]["bit_assignment"]
    fisher = cal["q3_fisher_err"]
    layers = [f"L{i:02d}" for i in range(28)]
    projs = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    plabels = ["q", "k", "v", "o", "gate", "up", "down"]

    fig = plt.figure(figsize=(TEXTW, 2.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.3], height_ratios=[1, 1, 1], wspace=0.3, hspace=0.62)

    x = np.arange(28)
    ax = fig.add_subplot(gs[0:1, 0])
    bi = [p50["unit_sensitivities"][l] for l in layers]
    ax.bar(x, bi, color=C1, width=0.75)
    ax.set_yscale("log")
    ax.set_ylabel("Block influence\n1 - cos (log)")
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xlim(-0.8, 27.8)
    ax.tick_params(labelbottom=False)
    panel_label(ax, "(a)")

    ax = fig.add_subplot(gs[1:3, 0])
    for meta, col, lab, ls in ((p50, C2, "50% global", "-"), (p75, C3, "75% global", "--")):
        ax.plot(x, [meta["unit_sparsities"][l] for l in layers], color=col, marker="o", markersize=2.8,
                linestyle=ls, label=lab)
        ax.axhline(meta["target_sparsity"], color=col, linewidth=0.7, linestyle=":")
    ax.axhspan(0.85, 0.9, color=GRID, alpha=0.6, linewidth=0)
    ax.axhspan(0.05, 0.10, color=GRID, alpha=0.6, linewidth=0)
    ax.set_ylim(0.05, 0.9)
    ax.set_xlim(-0.8, 27.8)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel("Transformer block")
    ax.set_ylabel("Allocated block sparsity")
    ax.legend(loc="lower right", handlelength=1.8, borderaxespad=0.2)
    panel_label(ax, "(b)")

    # (c) Fisher sensitivity at 3 bits, (d)/(e) bit maps
    sens = np.array([[fisher[f"{l}.{p}"]["3"] for l in layers] for p in projs])
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(np.log10(sens), aspect="auto", cmap="Blues", interpolation="nearest")
    ax.set_yticks([1.5, 5.0])
    ax.set_yticklabels(["attn", "MLP"], fontsize=6.6)
    ax.axhline(3.5, color="white", linewidth=1.2)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.tick_params(labelbottom=False, length=0)
    ax.set_title("Q3 sensitivity: Fisher-weighted 3-bit error", fontsize=7, loc="left", pad=2)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.04)
    cb.set_label(r"log$_{10}$", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    panel_label(ax, "(c)")

    bits = [2, 3, 4, 8]
    cmap = ListedColormap(["#c6dbf5", "#7fb0ec", "#257de0", "#0b3d7a"])
    norm = BoundaryNorm([1.5, 2.5, 3.5, 6, 9], cmap.N)
    for k, (assign, title, lab) in enumerate(((q4, "INT4 budget", "(d)"), (q3, "INT3 budget", "(e)"))):
        ax = fig.add_subplot(gs[1 + k, 1])
        M = np.array([[assign[f"{l}.{p}"] for l in layers] for p in projs])
        im2 = ax.imshow(M, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_yticks([1.5, 5.0])
        ax.set_yticklabels(["attn", "MLP"], fontsize=6.6)
        ax.axhline(3.5, color="white", linewidth=1.2)
        ax.set_xticks([0, 5, 10, 15, 20, 25])
        ax.tick_params(length=0)
        ax.grid(False)
        hist = {b: int((M == b).sum()) for b in bits}
        ax.set_title(f"Q3 bits, {title}: " + ", ".join(f"{hist[b]}x{b}b" for b in bits), fontsize=7, loc="left", pad=2)
        if k == 0:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Transformer block")
        if k == 1:
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(color=cmap(i), label=f"{b}-bit") for i, b in enumerate(bits)], ncol=1,
                      loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=6.6, handlelength=1.0, borderaxespad=0.0)
        panel_label(ax, lab)
    save(fig, "t1_allocation.pdf")


def fig_t1_calibration_diag():
    """Appendix: final-layer calibration error vs held-out WikiText-2 NLL, all 17 compressed conditions."""
    rows = t1_rows()
    from scipy.stats import pearsonr, spearmanr
    xs = [float(rows[c]["final_cal_layer_rel_l2"]) for c in T1_ORDER[1:]]
    for col in ("wt2_mean_nll", "hs_delta_acc_norm"):
        ys = [float(rows[c][col]) for c in T1_ORDER[1:]]
        print(f"  calibration error vs {col}: Pearson r={pearsonr(xs, ys)[0]:.3f}, "
              f"Spearman rho={spearmanr(xs, ys)[0]:.3f}, n={len(xs)}")
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.0), gridspec_kw=dict(wspace=0.35))
    for ax, ycol, ylab in ((axes[0], "wt2_mean_nll", "WikiText-2 mean NLL (nats)"),
                           (axes[1], "hs_delta_acc_norm", r"$\Delta$ HellaSwag acc_norm vs FP16")):
        for c in T1_ORDER[1:]:
            fam = t1_family(c)
            st = dict(color=INK, marker="D") if c == "p2_wanda_50_2to4" else FAMILY_STYLE[fam]
            ax.plot(float(rows[c]["final_cal_layer_rel_l2"]), float(rows[c][ycol]), linestyle="none",
                    marker=st["marker"], color=st["color"])
        ax.set_xlabel("Final-block calibration rel. L2 error")
        ax.set_ylabel(ylab)
    axes[0].set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    axes[0].yaxis.set_major_locator(FixedLocator([3, 4, 6, 10, 14]))
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].yaxis.set_major_formatter(ScalarFormatter())
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=FAMILY_STYLE[f]["color"], marker=FAMILY_STYLE[f]["marker"], linestyle="none",
                label=FAMILY_STYLE[f]["label"]) for f in ("P1", "P2", "P3", "Q1", "Q2", "Q3")]
    h.append(Line2D([], [], color=INK, marker="D", linestyle="none", label="2:4 Wanda"))
    fig.legend(handles=h, loc="upper center", ncol=4, fontsize=7, handlelength=1.0, bbox_to_anchor=(0.5, 1.13))
    save(fig, "t1_calibration_diag.pdf")


def fig_t1_outliers():
    """Appendix: Wanda-score outlier ratio and P3 dev candidate comparison."""
    w = load_json("task1", "wanda_score_distributions.json")
    layers = [f"L{i:02d}" for i in range(28)]
    projs = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    plabels = ["q", "k", "v", "o", "gate", "up", "down"]
    M = np.array([[w[f"{l}.{p}"]["outlier_ratio_5x"] * 100 for l in layers] for p in projs])
    rec = load_json("task1", "calibration_summary.json")["p3_recon_err"]
    R = np.array([[rec["0.5"][f"{l}.{p}"] for l in layers] for p in projs])
    fig, axes = plt.subplots(2, 1, figsize=(TEXTW, 2.4), gridspec_kw=dict(hspace=0.55))
    for ax, data, lab, title in ((axes[0], M, "% scores > 5x mean", "Wanda-score outlier ratio (OWL statistic)"),
                                 (axes[1], R, "rel. output error", "Isolated 50% Wanda pruning: calibration output error")):
        im = ax.imshow(data, aspect="auto", cmap="Blues", interpolation="nearest")
        ax.set_yticks(range(7))
        ax.set_yticklabels(plabels, fontsize=7)
        ax.set_xticks(range(0, 28, 3))
        ax.grid(False)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=7.5, loc="left", pad=2)
        cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
        cb.set_label(lab, fontsize=7)
        cb.ax.tick_params(labelsize=6.5)
    axes[1].set_xlabel("Transformer block")
    save(fig, "t1_sensitivity_appendix.pdf")


# ----------------------------------------------------------------------------------------------
# Task 2
# ----------------------------------------------------------------------------------------------
def fig_t2_attention():
    A = load_json("task2", "part_a_attention.json")["benchmarks"]
    ops = [("dense_causal", "dense (explicit)", C1, "o", "-"), ("tiled_64x64", "tiled online-softmax", C2, "s", "--"),
           ("sdpa_auto", "SDPA auto (efficient)", C3, "^", "-"), ("sdpa_math", "SDPA math", C7, "v", ":")]
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 1.65), gridspec_kw=dict(wspace=0.48))
    for ax, key, ylab, scale in ((axes[0], ("forward_only", "mean_ms"), "Forward time (ms)", 1),
                                 (axes[1], ("forward_plus_backward", "mean_ms"), "Fwd + bwd time (ms)", 1),
                                 (axes[2], ("forward_only", "peak_allocated_bytes"), "Fwd peak alloc. (MiB)", 2 ** 20)):
        for op, lab, col, mk, ls in ops:
            pts = sorted((r["L"], r[key[0]][key[1]] / scale) for r in A
                         if r["operator"] == op and r["dtype"] == "fp16" and r[key[0]]["status"] == "ok")
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, linestyle=ls, label=lab, markersize=3.5)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([256, 1024, 4096, 8192])
        ax.set_xticklabels(["256", "1K", "4K", "8K"])
        ax.set_xlabel("Sequence length L (FP16)")
        ax.set_ylabel(ylab)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.1), fontsize=7.2, handlelength=2.2)
    for ax, lab in zip(axes, "abc"):
        panel_label(ax, f"({lab})")
    save(fig, "t2_attention.pdf")


MQAR_MODELS = [  # (attn_mode, K, regime, label)
    ("dense", 4, "mixed", "Dense K=4"), ("dense", 8, "mixed", "Dense K=8"), ("dense", 16, "mixed", "Dense K=16"),
    ("dense", 16, "near", "Dense K=16 (near-trained)"),
    ("window", 4, "near", "Window K=4 (near)"), ("window", 8, "near", "Window K=8 (near)"),
    ("window", 16, "near", "Window K=16 (near)"), ("window", 16, "mixed", "Window K=16 (mixed)"),
    ("linear_elu", 4, "mixed", "Linear K=4"), ("linear_elu", 8, "mixed", "Linear K=8"),
    ("linear_elu", 16, "mixed", "Linear K=16"),
    ("local_dilated", 4, "mixed", "Local+dilated K=4"), ("local_dilated", 16, "mixed", "Local+dilated K=16"),
    ("gated_linear", 16, "mixed", "B3 gated linear K=16"),
]


def fig_t2_mqar():
    B = load_json("task2", "part_b_mqar.json")
    runs = B["runs"]
    fig = plt.figure(figsize=(TEXTW, 2.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.3], wspace=0.72)

    # (a) development accuracy curves at K=16 mixed-regime training, per seed
    ax = fig.add_subplot(gs[0, 0])
    series = [("dense", "mixed", "Dense", C1, "-"), ("linear_elu", "mixed", "Linear ELU+1", C2, "-"),
              ("local_dilated", "mixed", "Local+dilated", C3, "--"), ("window", "mixed", "Window W=64", C4, ":"),
              ("gated_linear", "mixed", "B3 gated", C7, "-.")]
    for mode, reg, lab, col, ls in series:
        first = True
        for r in runs:
            if r["attn_mode"] == mode and r["K"] == 16 and r["train_regime"] == reg:
                lc = r["learning_curve"]
                ax.plot([0] + [c["step"] for c in lc], [1 / 16] + [c["dev_overall_accuracy"] for c in lc],
                        color=col, linestyle=ls, linewidth=1.1, marker="o", markersize=2.2, label=lab if first else None)
                first = False
    ax.axhline(1 / 16, color=INK2, linewidth=0.7, linestyle=":")
    ax.text(4500, 1 / 16 + 0.02, "1/K", color=INK2, fontsize=7, ha="right")
    ax.set_xlabel("Optimizer update (K = 16)")
    ax.set_ylabel("Dev accuracy (3 seeds each)")
    ax.set_ylim(-0.02, 1.04)
    ax.set_xticks([0, 1500, 3000, 4500])
    ax.legend(loc="upper center", fontsize=6.6, handlelength=1.8, ncol=2, columnspacing=0.8,
              bbox_to_anchor=(0.45, -0.25), borderaxespad=0.0)
    panel_label(ax, "(a)")

    # (b) accuracy heatmap by distance bin, mean over seeds; plus test-time window control
    bins = ["[0,32)", "[32,64)", "[64,128)", "[128,256)"]
    rows, labels = [], []
    for mode, K, reg, lab in MQAR_MODELS:
        rs = [r for r in runs if r["attn_mode"] == mode and r["K"] == K and r["train_regime"] == reg]
        rows.append([np.mean([r["final_test"]["by_distance_bin"][b]["accuracy"] for r in rs]) for b in bins])
        labels.append(lab)
        if mode == "dense" and K == 16 and reg == "mixed":
            rows.append([np.mean([r["isolation_window_test"]["by_distance_bin"][b]["accuracy"] for r in rs]) for b in bins])
            labels.append("Dense K=16 + test mask")
    M = np.array(rows)
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(M, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.3,
                    color="white" if v > 0.55 else INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["0-31", "32-63", "64-127", "128-255"], fontsize=7)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=6.6)
    ax.set_xlabel("Source-query distance bin (tokens)")
    ax.grid(False)
    ax.tick_params(length=0)
    ax.axvline(1.5, color="white", linewidth=1.5)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("Test accuracy (%)", fontsize=7)
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(["0", "50", "100"])
    cb.ax.tick_params(labelsize=6.5)
    panel_label(ax, "(b)")
    save(fig, "t2_mqar.pdf")


KV_POLICIES = [("fp16_full", "FP16 full"), ("c2_sink_recent", "Sink+recent"), ("c2_question_aware", "Question-aware"),
               ("c3_tokenwise_int4", "Token-wise INT4"), ("c3_kivi_int4", "KIVI INT4"), ("c4_hybrid_int2_fp16", "Hybrid FP16/INT2")]


def fig_t2_kv():
    C = load_json("task2", "part_c_kv_memory.json")["per_policy_records"]
    cols = [("target_tokens", 2048, "2K"), ("target_tokens", 4096, "4K"), ("position", "start", "start"),
            ("position", "middle", "mid"), ("position", "end", "end"), ("distractors", 0, "0"),
            ("distractors", 2, "2"), ("distractors", 8, "8")]
    M = np.zeros((len(KV_POLICIES), len(cols)))
    E = np.full((len(KV_POLICIES), len(cols)), np.nan)
    for i, (p, _) in enumerate(KV_POLICIES):
        recs = C[p]
        for j, (f, v, _) in enumerate(cols):
            sel = [r for r in recs if r[f] == v]
            M[i, j] = np.mean([r["exact_match"] for r in sel])
            ev = [r["evidence_retained_frac"] for r in sel if r["evidence_retained_frac"] is not None]
            if ev and p != "fp16_full":
                E[i, j] = np.mean(ev)
    fig = plt.figure(figsize=(TEXTW, 1.8))
    cell_h = 0.115  # figure fraction per row, identical in both panels
    top = 0.80
    axL = fig.add_axes([0.175, top - 6 * cell_h, 0.33, 6 * cell_h])
    axR = fig.add_axes([0.535, top - 3 * cell_h, 0.33, 3 * cell_h])
    for k, (ax, D, title, rowsel) in enumerate((
            (axL, M, "(a) Exact-match accuracy (%)", list(range(len(KV_POLICIES)))),
            (axR, E, "(b) Gold-evidence tokens kept in FP16 (%)", [1, 2, 5]))):
        D = D[rowsel]
        ax.imshow(np.nan_to_num(D, nan=0), aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        for i in range(D.shape[0]):
            for j in range(D.shape[1]):
                v = D[i, j]
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.8,
                        color="white" if v > 0.55 else INK)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([c[2] for c in cols], fontsize=7)
        ax.set_yticks(range(len(rowsel)))
        ax.set_yticklabels([KV_POLICIES[i][1] for i in rowsel], fontsize=7)
        if k == 1:
            ax.yaxis.tick_right()
        ax.grid(False)
        ax.tick_params(length=0)
        for xline in (1.5, 4.5):
            ax.axvline(xline, color="white", linewidth=2)
        ax.set_title(title, fontsize=7.5, loc="left", pad=12)
        for xc, lab in ((0.5, "context"), (3, "evid. position"), (6, "distractors")):
            ax.text(xc, -0.6, lab, ha="center", va="bottom", fontsize=6.4, color=INK2)
    axR.text(0.0, -0.55, "Rows: the policies that drop tokens\nor keep a selected subset in FP16.",
             transform=axR.transAxes, fontsize=6.6, color=INK2, va="top")
    save(fig, "t2_kv_breakdown.pdf")


# ----------------------------------------------------------------------------------------------
# Task 3
# ----------------------------------------------------------------------------------------------
DRAFTS = [("original", "Original 0.5B", INK2), ("off_policy_s6304", "Off-policy s6304", C1),
          ("off_policy_s6305", "Off-policy s6305", C1), ("on_policy_s6304", "On-policy s6304", C2),
          ("on_policy_s6305", "On-policy s6305", C2)]


def fig_t2_kv_masks(case_id="KV-2048-middle-0-00"):
    """Appendix: FP16 position-selection masks for one aligned qualitative prompt, with the gold evidence span."""
    P = load_json("task2", "part_c_kv_memory.json")
    q = [c for c in P["aligned_qualitative_cases"] if c["id"] == case_id][0]
    lp = q["l_pre"]
    ev = q["evidence_token_indices"]
    sel = q["fp16_selections_by_sample_layer"]
    pols = [("c2_sink_recent", "Sink+recent eviction"), ("c2_question_aware", "Question-aware eviction"),
            ("c4_hybrid_fp16", "Hybrid: FP16 positions (rest INT2)")]
    layers = ["0", "14", "27"]
    fig, axes = plt.subplots(3, 1, figsize=(TEXTW, 2.6), sharex=True, gridspec_kw=dict(hspace=0.55))
    for ax, (pk, title) in zip(axes, pols):
        rows, labels = [], []
        for L in layers:
            for h, pos in enumerate(sel[L][pk]):
                m = np.zeros(lp)
                m[np.asarray(pos, dtype=int)] = 1
                rows.append(m)
                labels.append(f"L{L} h{h}")
        M = np.array(rows)
        ax.imshow(M, aspect="auto", cmap=ListedColormap(["#eef3fb", C1]), interpolation="nearest", vmin=0, vmax=1)
        ax.axvspan(min(ev) - 0.5, max(ev) + 0.5, color=C2, alpha=0.45, linewidth=0)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=6.3)
        ax.tick_params(length=0)
        ax.grid(False)
        kept = 100 * M[:, ev].mean()
        gen = q["generations"]["c4_hybrid_int2_fp16" if pk == "c4_hybrid_fp16" else pk]["generated_text"]
        ax.set_title(f"{title}: {M.mean() * 100:.0f}% of positions in FP16, {kept:.0f}% of evidence kept, "
                     f"answer '{gen}' (gold {q['generations']['fp16_full']['gold_code']})", fontsize=7, loc="left", pad=2)
    axes[-1].set_xlabel(f"Pre-question cache position ({case_id}; orange band: gold evidence)")
    save(fig, "t2_kv_masks_appendix.pdf")


def fig_t3_distill_align():
    curves = load_csv("task3", "analysis", "distillation_curves.csv")
    by = load_csv("task3", "analysis", "alignment_by_bank.csv")
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 1.75), gridspec_kw=dict(wspace=0.3, width_ratios=[1, 1.35]))

    ax = axes[0]
    for run, col, ls in (("off_policy_s6304", C1, "-"), ("off_policy_s6305", C1, "--"),
                         ("on_policy_s6304", C2, "-"), ("on_policy_s6305", C2, "--")):
        rs = [r for r in curves if r["run"] == run]
        x = np.array([int(r["teacher_scored_tokens_total"]) for r in rs]) / 1000
        y = np.array([float(r["loss_kl_per_token"]) for r in rs])
        k = 10
        ys = np.convolve(y, np.ones(k) / k, mode="valid")
        ax.plot(x, y, color=col, linewidth=0.4, alpha=0.35)
        ax.plot(x[k - 1:], ys, color=col, linestyle=ls, linewidth=1.3, label=run.replace("_policy_s", "-policy s"))
    ax.set_xlabel("Teacher-scored tokens (thousands)")
    ax.set_ylabel("Forward KL per token (nats)")
    ax.set_ylim(0, 0.42)
    ax.legend(loc="upper right", fontsize=6.6, handlelength=1.8, borderaxespad=0.1)
    panel_label(ax, "(a)")

    ax = axes[1]
    banks = [("teacher", "Teacher"), ("exact_spec_original_gamma4", "Exact spec."), ("original_draft", "Orig. draft"),
             ("student_off_policy_s6304", "Off s6304"), ("student_off_policy_s6305", "Off s6305"),
             ("student_on_policy_s6304", "On s6304"), ("student_on_policy_s6305", "On s6305")]
    groups = [("original", ["original"], "Original 0.5B", INK2, "o"),
              ("off", ["off_policy_s6304", "off_policy_s6305"], "Off-policy (2 seeds)", C1, "s"),
              ("on", ["on_policy_s6304", "on_policy_s6305"], "On-policy (2 seeds)", C2, "^")]
    xs = np.arange(len(banks))
    for gi, (g, ds, lab, col, mk) in enumerate(groups):
        vals = []
        for b, _ in banks:
            v = [float(r["expected_accept"]) for r in by if r["bank"] == b and r["draft"] in ds and r["range"] == "short_1_64"]
            vals.append(v)
        off = (gi - 1) * 0.22
        m = [np.mean(v) for v in vals]
        lo = [np.mean(v) - min(v) for v in vals]
        hi = [max(v) - np.mean(v) for v in vals]
        ax.errorbar(xs + off, m, yerr=[lo, hi], color=col, marker=mk, linestyle="none", markersize=4,
                    elinewidth=0.9, capsize=1.5, label=lab)
    ax.axvline(2.5, color=GRID, linewidth=1.0)
    ax.text(1.0, 0.912, "fixed course\nbanks", ha="center", va="top", fontsize=6.6, color=INK2)
    ax.text(4.5, 0.912, "own-student\nrollout banks", ha="center", va="top", fontsize=6.6, color=INK2)
    ax.set_xticks(xs)
    ax.set_xticklabels([b[1] for b in banks], fontsize=6.8, rotation=25, ha="right")
    ax.set_ylabel(r"Expected acceptance $1-$TV")
    ax.set_ylim(0.805, 0.92)
    ax.legend(loc="lower left", fontsize=6.4, handlelength=1.0, borderaxespad=0.1, ncol=3, columnspacing=0.6)
    panel_label(ax, "(b)")
    save(fig, "t3_distill_align.pdf")


def fig_t3_speed():
    from matplotlib.lines import Line2D
    cond = load_csv("task3", "analysis", "speed_main_conditions.csv")
    bd = load_csv("task3", "analysis", "speed_main_breakdown.csv")
    wl = load_csv("task3", "analysis", "alignment_by_workload.csv")
    fig = plt.figure(figsize=(TEXTW, 1.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.6)

    # (a) measured vs predicted speedup
    ax = fig.add_subplot(gs[0, 0])
    for d, lab, col in DRAFTS:
        for g, mk in (("2", "o"), ("4", "s")):
            r = [x for x in cond if x["draft"] == d and x["gamma"] == g][0]
            ci = json.loads(r["measured_S_per_prompt_mean_ci"])
            pred = float(r["S_hat_alpha_trajectory"])
            ax.errorbar(pred, ci["mean"], yerr=[[ci["mean"] - ci["ci95"][0]], [ci["ci95"][1] - ci["mean"]]],
                        color=col, marker=mk, mfc=col if "6305" not in d else "white", linestyle="none",
                        markersize=4, elinewidth=0.8)
    lim = (0.7, 1.05)
    ax.plot(lim, lim, color=INK2, linewidth=0.7, linestyle=":")
    ax.axhline(1, color=INK2, linewidth=0.7)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel(r"Predicted $\hat S$")
    ax.set_ylabel("Measured throughput ratio")
    h = [Line2D([], [], color=INK2, marker="o", linestyle="none", label=r"$\gamma$=2"),
         Line2D([], [], color=INK2, marker="s", linestyle="none", label=r"$\gamma$=4")]
    h += [Line2D([], [], color=c, marker="o", linestyle="none", label=l)
          for c, l in ((INK2, "original"), (C1, "off-policy"), (C2, "on-policy"))]
    ax.legend(handles=h, loc="upper left", fontsize=6.2, handlelength=0.8, borderaxespad=0.1, labelspacing=0.2)
    panel_label(ax, "(a)")

    # (b) expected acceptance on teacher bank vs measured accepted/examined on speculative trajectories
    ax = fig.add_subplot(gs[0, 1])
    wmk = {"math": "o", "short_familiar": "s", "short_shifted": "^"}
    for d, lab, col in DRAFTS:
        for w, mk in wmk.items():
            e = [float(r["expected_accept"]) for r in wl if r["draft"] == d and r["bank"] == "teacher"
                 and r["workload"] == w and r["range"] == "short_1_64"][0]
            m = [float(r["accepted_per_examined"]) for r in bd if r["draft"] == d and r["gamma"] == "4"
                 and r["by"] == "workload" and r["group"] == w][0]
            ax.plot(e, m, marker=mk, color=col, linestyle="none", markersize=4,
                    mfc=col if "6305" not in d else "white")
    lim = (0.7, 0.95)
    ax.plot(lim, lim, color=INK2, linewidth=0.7, linestyle=":")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel(r"Expected $1-$TV (teacher bank)")
    ax.set_ylabel(r"Measured acc./examined, $\gamma$=4")
    h = [Line2D([], [], color=INK2, marker=m, linestyle="none", label=w.replace("short_", "")) for w, m in wmk.items()]
    ax.legend(handles=h, loc="upper left", fontsize=6.2, handlelength=0.8, borderaxespad=0.1, labelspacing=0.2)
    panel_label(ax, "(b)")

    # (c) time per output token, decomposed (sum over 240 runs / tokens), horizontal stacked bars
    ax = fig.add_subplot(gs[0, 2])
    comps = [("draft_propose", "draft proposals", C1), ("target_verify", "target verify", C2),
             ("prefill", "prefill", C3), ("accept_residual", "accept/resid.", C4),
             ("cache_rollback", "rollback", C5), ("host_overhead", "host", C7)]
    bars = []
    for d, lab in (("original", "Orig."), ("off_policy_s6304", "Off"), ("on_policy_s6304", "On")):
        for g in ("2", "4"):
            r = [x for x in cond if x["draft"] == d and x["gamma"] == g][0]
            td = json.loads(r["time_decomposition_s_total"])
            ntok = float(r["mean_output_tokens_spec"]) * int(r["n_runs"])
            bars.append((f"{lab} " + r"$\gamma$=" + g, {k: 1000 * td[k] / ntok for k, _, _ in comps},
                         1000 * float(r["mean_target_latency_s"]) / float(r["mean_output_tokens_target_only"])))
    y = np.arange(len(bars))[::-1]
    left = np.zeros(len(bars))
    for k, lab, col in comps:
        v = np.array([b[1][k] for b in bars])
        ax.barh(y, v, left=left, color=col, height=0.66, label=lab, edgecolor="white", linewidth=0.5)
        left += v
    ax.plot([b[2] for b in bars], y, linestyle="none", marker="|", markersize=9, markeredgewidth=1.6, color=INK,
            label="target-only")
    ax.set_yticks(y)
    ax.set_yticklabels([b[0] for b in bars], fontsize=6.8)
    ax.set_xlabel("ms per output token")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", fontsize=6.2, handlelength=0.9, ncol=3, columnspacing=0.6, labelspacing=0.2,
              bbox_to_anchor=(0.3, -0.24), borderaxespad=0.0)
    panel_label(ax, "(c)", x=-0.42)
    save(fig, "t3_speed.pdf")


def fig_t3_position():
    """Appendix: expected acceptance by response-position bin and workload on the teacher bank."""
    pb = load_csv("task3", "analysis", "alignment_by_position_bin.csv")
    bins = ["[1,16]", "[17,32]", "[33,64]"]
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 1.75), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, w in zip(axes, ("math", "short_familiar", "short_shifted")):
        for d, lab, col in DRAFTS:
            ys = []
            for b in bins:
                v = [float(r["expected_accept"]) for r in pb if r["draft"] == d and r["bank"] == "teacher"
                     and r["workload"] == w and r["position_bin"] == b]
                ys.append(v[0] if v else np.nan)
            ax.plot(range(3), ys, color=col, marker="o", linestyle="--" if "6305" in d else "-",
                    mfc=col if "6305" not in d else "white", label=lab, markersize=3.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["1-16", "17-32", "33-64"])
        ax.set_xlim(-0.3, 2.3)
        ax.set_title(w.replace("_", " "), fontsize=7.5, loc="left")
        ax.set_xlabel("Response position bin")
    axes[0].set_ylabel(r"Expected $1-$TV (teacher bank)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=7, handlelength=1.8, bbox_to_anchor=(0.5, 1.12))
    save(fig, "t3_position_appendix.pdf")


if __name__ == "__main__":
    fig_t1_tradeoff()
    fig_t1_allocation()
    fig_t1_calibration_diag()
    fig_t1_outliers()
    fig_t2_attention()
    fig_t2_mqar()
    fig_t2_kv()
    fig_t3_distill_align()
    fig_t3_speed()
    fig_t3_position()
    fig_t2_kv_masks()
