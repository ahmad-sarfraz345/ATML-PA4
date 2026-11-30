# ATML Programming Assignment 4 (Fall 2026)

Repository for EE-5102/CS-6304 Programming Assignment 4: model compression, efficient attention & KV-cache memory, and policy distillation for speculative decoding.

## Repository Structure

```text
ATML-PA4/
├── ATML_PA4.pdf               # Assignment specification
├── requirements.txt           # Pinned Python dependencies
├── run_task1_kaggle.ipynb     # End-to-end Kaggle notebook for Task 1
├── run_task2_kaggle.ipynb     # End-to-end Kaggle notebook for Task 2
├── run_task3_kaggle.ipynb     # End-to-end Kaggle notebook for Task 3
├── src/
│   ├── task1/                 # Task 1: Pruning & Weight-Only Quantization
│   │   ├── config.py          # Seeds, constants, model/dataset specs, method grids
│   │   ├── data.py            # Loaders for locked public manifests & HellaSwag formatting
│   │   ├── model_utils.py     # Qwen2.5-1.5B loading, eligible projections, tied-param accounting
│   │   ├── calibration.py     # Blockwise calibration activation norms, Gram matrices, Fisher, ShortGPT BI
│   │   ├── evaluation.py      # PPL (WikiText-2, C4), HellaSwag, latency/VRAM benchmarks, qualitative cases
│   │   ├── pruning.py         # P1 Magnitude, P2 Wanda, P3 Nonuniform (dev-selected), 2:4 diagnostic
│   │   ├── quantization.py    # Q1 Uniform PTQ, Q2 AWQ + folding, Q3 Mixed-Precision MILP, bit-packing
│   │   ├── stats.py           # Paired 95% bootstrap CIs and calibration-vs-held-out diagnostics
│   │   └── run_task1.py       # End-to-end Task 1 orchestrator + results exporter
│   └── task2/                 # Task 2: Attention & Context Memory (Parts A, B, C)
│       ├── config.py          # Part A/B/C constants, seeds, budgets
│       ├── part_a_attention.py# A1 dense, A2 tiled online-softmax, A3 SDPA backend benchmarks
│       ├── part_b_mqar.py     # B1/B2/B3 MQAR models, training, distance/offset diagnostics, sweeps
│       ├── part_c_kv_cache.py # C1-C5 KV eviction, INT4 layouts, hybrid FP16+INT2, microbenchmarks
│       └── run_task2.py       # End-to-end Task 2 orchestrator + results exporter
│   └── task3/                 # Task 3: Policy Distillation & Speculative Decoding
│       ├── config.py          # Models, budgets, seeds, recorded design decisions
│       ├── data.py            # GSM8K/short-form loading, chat format, quota schedule, answer scoring
│       ├── models.py          # Pinned-revision FP16 model/tokenizer loading
│       ├── spec_decode.py     # Exact speculative sampling, toy Markov chi-square, KV rollback, timing, cost model
│       ├── distill.py         # Teacher pool, off/on-policy forward-KL LoRA distillation, adapter merging
│       ├── metrics.py         # KL/TV/agreement/expected-acceptance on prefix banks, bootstrap
│       ├── evaluate.py        # Sanity checks, prefix banks, answer quality, timed benchmarks
│       ├── analysis.py        # Report tables (CSV/JSON) from saved stage outputs
│       └── run_task3.py       # Resumable stage orchestrator (2-GPU untimed stages, 1-GPU timing)
├── results/                   # Saved outputs of the Kaggle runs used in the report (see "Results" below)
├── report/                    # LaTeX report, figure/table scripts, Overleaf zip and compiled preview
└── tests/
    ├── test_task1_unit.py     # Unit tests for Task 1 bit-packing, byte accounting, tied params, sparsity
    ├── test_task2_unit.py     # Unit tests for Task 2 tiled attention, MQAR masks/gates, KV packing & budgets
    └── test_task3_unit.py     # Unit tests for Task 3 sampler exactness, cache rollback, update splitting, scoring
```

## Reproducing Task 1

### 1. Prepare Datasets
Clone the course data repository and materialize the locked public selections:
```bash
git clone https://github.com/AbDu11aHHH/atml-pa4-datasets.git
pip install -r requirements.txt
python atml-pa4-datasets/scripts/setup_data.py --public
python atml-pa4-datasets/scripts/check_setup.py
```

### 2. Run Task 1
On a CUDA GPU (tested for Kaggle `T4 x2`, using `cuda:0` for single-GPU timing/memory consistency):
```bash
python -m unittest discover -s tests -v
python -m src.task1.run_task1 --data-root ./atml-pa4-datasets --output-dir ./results/task1
```
Or upload and run `run_task1_kaggle.ipynb` on Kaggle, which clones this repository, runs dataset preparation, executes Task 1 end-to-end, and exports `task1_results.zip`.

## Task 1 Design Choices

* **Zero-point storage (Q1–Q3)**: Stored in `FP16` alongside `FP16` group scales (`group_size=128`), giving `4` metadata bytes per 128-weight group (`16b + 4` bytes/group).
* **P3 Nonuniform Pruning**: Evaluated candidate sensitivity measures (block-level ShortGPT BI, block-level OWL outlier ratio, projection-level OWL outlier ratio, projection-level calibration output reconstruction error) on the 32-sequence C4 development split under $0.10 \le s_\ell \le 0.85$ with exact integer zeroed-weight matching, retaining all candidate dev evaluations.
* **Q2 AWQ Search & Folding**: Searches $\alpha \in \{0.0, 0.1, \dots, 1.0\}$ over calibration Gram matrices $X X^\top$. Jointly folds shared `qkv` scales into `input_layernorm`, shared `gate/up` scales into `post_attention_layernorm`, and `down_proj` inverse scales into `up_proj` before quantization; serializes `o_proj` compensating FP16 channel scales (`3,072` bytes/layer) and verifies pre-rounding output equivalence.
* **Q3 Mixed-Precision AWQ**: Per-projection bit-width assignment over $\{2, 3, 4, 8\}$ solved via exact Multiple-Choice Integer Linear Programming (`scipy.optimize.milp`) matching Q2 uniform-INT4 and uniform-INT3 total packed bytes; sensitivity metric (relative output MSE vs. diagonal-Fisher weighted quantization error) selected via the 32-sequence C4 development split.

## Reproducing Task 2

```bash
python -m unittest tests/test_task2_unit.py -v
python -m src.task2.run_task2 --data-root ./atml-pa4-datasets --output-dir ./results/task2 --parts A B C
```
Or upload and run `run_task2_kaggle.ipynb` on Kaggle (`T4 x2`, using `cuda:0`) to produce `task2_results.zip`.

## Task 2 Design Choices

* **Part A Tile Sizes**: Verifies `(32, 32)`, `(64, 64)`, `(128, 128)` at $L=512$ and benchmarks `(64, 64)` across $L \in \{256..8192\}$ (exact divisor of all lengths with balanced tile register footprint). Python tiled backward uses autograd and its intermediate-retention limitation is reported explicitly.
* **Part B Classification Head & Training Stream**: Uses a 64-way value-space linear head (`128..191`) matching the `1/64` chance baseline, and streams `144,000` fresh deterministic `make_example('train', ...)` sequences per `(K, regime)` run.
* **Part B3 Controlled Intervention**: Per-head input/forget-gated linear attention (`S_t = alpha_t S_{t-1} + beta_t phi(k_t) v_t^T`, chunked exact scan) adding `+0.47%` parameters (2,064) (`< 5%`) and matching `ELU+1` persistent state bytes (`16,896` B/layer FP32) 1:1. The forget-gate bias is initialized to `10.0` (`sigmoid(10) ≈ 0.99995` retention/token), so B3 starts almost exactly as the ELU+1 baseline and can only learn to forget. Two earlier initializations stayed on the `1/K` plateau for all three seeds and are reported: bias `2.0` (`0.88`/token, ≈1e-7 retention after 128 tokens; `results/task2_run0_b3bias2/`) and bias `5.0` (`0.993`/token). The choice of `10.0` follows from the training/dev curves (the plateau that ELU+1 escapes only by a seed-dependent jump), not from test accuracy.
* **Part C Granularity & Position-Index Accounting**: Independent per-`(layer, kv_head)` SnapKV-style retention using `q_proj` + rotary embeddings + FP32 masked attention on the working SDPA model; stores `uint16` original rotary position IDs (`2` bytes/entry/unit) inside the matched $M_4(L_{\text{pre}})$ serialized byte budget. Splits strictly at `\nQUESTION_BEGIN\n`.
* **Part C KV Quantizer Convention (zero-point handling)**: Asymmetric quantization per 64-element group with an FP16 scale and an FP16 integer zero-point as the offset (4 metadata bytes/group): `s = max((max − min)/(2^b − 1), max(|min|, |max|)/1024)`, `z = round(−min/s)` (**not** clamped), `q = clip(round(x/s) + z, 0, 2^b − 1)`, `x̂ = s·(q − z)`. The grid is aligned with zero for every group; the scale floor keeps `|z| ≤ 1024` (exact in FP16) and its activation count is recorded per prompt (`quant_groups_scale_floor_active`). Two earlier conventions were run and are kept as documented failures: (1) zero-point clamped to `[0, 2^b − 1]` saturated channel-wise key groups that do not straddle zero (Qwen2.5 per-channel key offsets): ≈96% key error, KIVI INT4 1.1%, hybrid 0%; (2) min-anchored offset (`x̂ = s·q + min`) fixed those (KIVI 100%, hybrid 99.4%) but misplaced the grid for outlier-dominated token-wise key groups: key error 7.3% → 14.7%, token-wise INT4 92.8% → 0%.

## Reproducing Task 3

```bash
python -m unittest tests.test_task3_unit -v
python scripts/setup_data.py --public            # inside atml-pa4-datasets (GSM8K rows)
python -m src.task3.run_task3 --data-root ./atml-pa4-datasets --output-dir ./results/task3 \
    --work-dir ./task3_work --zip-path ./task3_results.zip
```
Or upload and run `run_task3_kaggle.ipynb` on Kaggle (`T4 x2`, ~4.5–5.5 h) to produce `task3_results.zip`. Every stage
(`sanity, pool, banks_course, train, student_banks, quality, bank_metrics, speed, analysis`) can also be run alone with
`--stage`, and finished stages are skipped on re-runs (`--force` recomputes). Untimed stages run on both GPUs in
parallel; all latency/throughput measurements run on GPU 0 with nothing else executing. Merged checkpoints are written to
`--work-dir` and are not zipped (they are rebuilt from the base model + saved adapter when missing).

## Task 3 Design Choices

* **Prompt format**: one user turn with the raw GSM8K question / short-form instruction in Qwen's chat template (default
  system prompt, no added instruction), identical to the course prefix-bank recipe; EOS = Qwen `generation_config` ids
  `{151645, 151643}`; temperature 1, top-p 1, no top-k, no repetition penalty.
* **Prefix banks (deviation)**: `setup_data.py --prefix-banks` fails on transformers 4.57.1 (`generate()` rejects its
  `generator=` argument) and would otherwise sample with Qwen's default `repetition_penalty=1.1`, i.e. not the
  temperature-1 target law. Teacher and original-draft banks are therefore regenerated with our own sampler using the
  course recipe exactly (same prompts, per-prompt seeds `6304 + 10007·j (+123)`, and position-selection rule). The
  exact-speculative (γ = 4, original draft) and the four trained-student banks use the same rule.
* **Exact speculative sampling**: batch size 1 (no padding); caches always cover a prefix of the committed sequence and are
  cropped to `len(prefix) + n_accepted` after each round; proposals shrink near the length cap (`γ_eff = min(γ, remaining − 1)`).
  Verified by a 100,000-sample 3-symbol Markov χ² test (and a rejected negative control that samples rejections from `p`),
  tiny-model cache-consistency and joint-law tests, and real-model full-acceptance/one-token/EOS/cap/cache checks.
* **Distillation schedule**: one fixed round-robin permutation (seed 6304) per category, shared by all runs; categories
  interleaved proportionally to their 30k/10k quotas; exactly 256 teacher-scored tokens per update, splitting a response
  at the boundary (its remaining positions are re-forwarded with the updated student). One shared frozen teacher pool,
  covering the quota once, is used by both off-policy seeds; its generation cost is reported. Training seeds change the
  LoRA initialization and on-policy rollouts. LoRA via `peft` (FP32 adapters, FP16 autocast + dynamic loss scaling).
* **Scoring**: math = last `\boxed{}` content, else last number; short form = gold as a whole word (case-insensitive) for
  correctness and exact trimmed match for format compliance. Standalone accuracy uses temperature-1 sampling, 2 paired
  repetitions, caps 512/32; the 1.5B target is evaluated as a reference.
* **Cost model**: `Ŝ = (1 + Σ_{j≤γ} α^j) / (γc + v_γ)`, with `c` and `v_γ` measured at contexts of 64/128/256/512 tokens
  built from real prompts. The EOS-ignoring fixed-64 diagnostic uses the first 24 GSM8K test prompts; the unmerged-adapter
  timing uses the on-policy seed-6304 adapter.

## Results

The `results/` folder holds the outputs of the Kaggle runs reported in the PDF, as machine-readable JSON, CSV and JSONL files:

* `results/task1/`: per-condition summaries (`conditions/*.json`, `summary_table.csv`), per-window NLL (`ppl_windows/`), per-example HellaSwag scores (`hellaswag_scores/`), calibration and sensitivity statistics, P3/Q3 development selections, bootstrap CIs and qualitative cases.
* `results/task2/`: Part A benchmarks, Part B runs with learning curves, Part C per-prompt records and microbenchmarks. `PROVENANCE.md` explains that Parts A/B come from run 2 and Part C from the final Part-C-only run.
* `results/task2_run0_b3bias2/`, `results/task2_run1_kivibug_b3bias5/`, `results/task2_run2_minoffset_b3bias10/`: superseded runs kept as evidence for the documented deviations (B3 initializations and KV zero-point conventions).
* `results/task3/`: sampler checks, teacher pool, prefix banks, per-position bank metrics, training curves, LoRA adapters (`runs/*/adapter`, merged checkpoints are rebuilt from them), answer quality, speed runs and analysis tables.

## Report

`report/main.tex` is the PDF report. `report/make_figures.py` and `report/make_tables.py` regenerate every figure and table from `results/` (see `report/README.md`); `report/pa4_report_overleaf.zip` can be uploaded to Overleaf directly.

## Attribution

* **Wanda** pruning score ($|W_{ij}|\|X_{j,:}\|_2$) adapted from Sun et al. (2024), *A Simple and Effective Pruning Approach for Large Language Models*.
* **AWQ** activation-aware scaling and algebraic folding adapted from Lin et al. (2024), *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration*.
* **OWL** outlier-weighed layerwise sparsity and **ShortGPT** block influence adapted from Yin et al. (2024) and Men et al. (2025).
* **HellaSwag** prompt preprocessing and `acc_norm` scoring follow the `lm-evaluation-harness` convention (Gao et al., 2024).
* **FlashAttention** online softmax tiling, **Longformer** sliding/dilated attention, **ELU+1** linear attention, **MQAR**, **SnapKV**, and **KIVI** follow Dao et al. (2022), Beltagy et al. (2020), Katharopoulos et al. (2020), Arora et al. (2024), Li et al. (2024), and Liu et al. (2024).
* **Exact speculative sampling** follows Leviathan et al. (2023); on-/off-policy distillation follows DistillSpec (Zhou et al., 2024) and GKD (Agarwal et al., 2024); LoRA (Hu et al., 2022) uses the Hugging Face `peft` library. The prefix-bank position-selection rule is copied from the course `setup_data.py`.
* Course dataset manifests and setup scripts come from `atml-pa4-datasets`.
