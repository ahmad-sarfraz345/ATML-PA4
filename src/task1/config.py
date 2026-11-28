"""Configuration constants and experimental protocols for Task 1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

SEED: int = 6304
MODEL_ID: str = "Qwen/Qwen2.5-1.5B"

# Eligible projections per Transformer block (embeddings, norms, biases, lm_head excluded)
ELIGIBLE_PROJECTIONS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Pruning protocol
PRUNING_SPARSITIES: Tuple[float, ...] = (0.25, 0.50, 0.75)
P3_SPARSITIES: Tuple[float, ...] = (0.50, 0.75)
P3_MIN_SPARSITY: float = 0.10
P3_MAX_SPARSITY: float = 0.85

# Quantization protocol
QUANT_GROUP_SIZE: int = 128
QUANT_BITS_UNIFORM: Tuple[int, ...] = (8, 4, 3)
QUANT_BITS_MIXED: Tuple[int, ...] = (2, 3, 4, 8)
AWQ_ALPHA_GRID: Tuple[float, ...] = tuple(round(0.1 * i, 1) for i in range(11))

# Evaluation & benchmarking protocol
HELLASWAG_DIAGNOSTIC_COUNT: int = 512
HELLASWAG_FULL_COUNT: int = 2000
TIMING_WARMUP_REPS: int = 3
TIMING_REPS: int = 10  # >= 5 required
PREFILL_LENGTHS: Tuple[int, ...] = (512, 2048)
DECODE_STEPS: int = 64
BOOTSTRAP_RESAMPLES: int = 2000

# Conditions requiring full 2,000-ID HellaSwag evaluation (all others use first 512 IDs)
FULL_HELLASWAG_CONDITIONS = frozenset(
    {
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
)


@dataclass
class Task1Config:
    data_root: str
    output_dir: str
    seed: int = SEED
    device: str = "cuda:0"
    eval_batch_size_ppl: int = 8
    eval_batch_size_hs: int = 16
    cal_batch_size: int = 4
    fisher_num_seqs: int = 64
    timing_warmup: int = TIMING_WARMUP_REPS
    timing_reps: int = TIMING_REPS
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES
    awq_alphas: Tuple[float, ...] = field(default_factory=lambda: AWQ_ALPHA_GRID)
