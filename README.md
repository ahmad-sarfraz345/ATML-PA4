# ATML Programming Assignment 4 (Fall 2026)

Repository for EE-5102/CS-6304 Programming Assignment 4: model compression, efficient attention & KV-cache memory, and policy distillation for speculative decoding.

## Repository Structure

```text
ATML-PA4/
├── ATML_PA4.pdf               # Assignment specification
├── requirements.txt           # Pinned Python dependencies
├── run_task1_kaggle.ipynb     # End-to-end Kaggle notebook for Task 1
├── src/
│   └── task1/                 # Task 1: Pruning & Weight-Only Quantization
│       ├── config.py          # Seeds, constants, model/dataset specs, method grids
│       ├── data.py            # Loaders for locked public manifests & HellaSwag formatting
│       ├── model_utils.py     # Qwen2.5-1.5B loading, eligible projections, tied-param accounting
│       ├── calibration.py     # Blockwise calibration activation norms, Gram matrices, Fisher, ShortGPT BI
│       ├── evaluation.py      # PPL (WikiText-2, C4), HellaSwag, latency/VRAM benchmarks, qualitative cases
│       ├── pruning.py         # P1 Magnitude, P2 Wanda, P3 Nonuniform (dev-selected), 2:4 diagnostic
│       ├── quantization.py    # Q1 Uniform PTQ, Q2 AWQ + folding, Q3 Mixed-Precision MILP, bit-packing
│       ├── stats.py           # Paired 95% bootstrap CIs and calibration-vs-held-out diagnostics
│       └── run_task1.py       # End-to-end Task 1 orchestrator + results exporter
└── tests/
    └── test_task1_unit.py     # Unit tests for bit-packing, byte accounting, tied params, exact sparsity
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

## Attribution

* **Wanda** pruning score ($|W_{ij}|\|X_{j,:}\|_2$) adapted from Sun et al. (2024), *A Simple and Effective Pruning Approach for Large Language Models*.
* **AWQ** activation-aware scaling and algebraic folding adapted from Lin et al. (2024), *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration*.
* **OWL** outlier-weighed layerwise sparsity and **ShortGPT** block influence adapted from Yin et al. (2024) and Men et al. (2025).
* **HellaSwag** prompt preprocessing and `acc_norm` scoring follow the `lm-evaluation-harness` convention (Gao et al., 2024).
* Course dataset manifests and setup scripts come from `atml-pa4-datasets`.
