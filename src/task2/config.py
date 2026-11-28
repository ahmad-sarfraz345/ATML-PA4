"""Configuration constants for ATML PA4 Task 2 (Parts A, B, and C)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

SEED: int = 6304
MQAR_SEEDS: Tuple[int, ...] = (6304, 6305, 6306)

# Part A: Exact Attention Operators
PART_A_B: int = 2
PART_A_H: int = 4
PART_A_DH: int = 64
PART_A_LENGTHS: Tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192)
PART_A_PRIMARY_TILE: Tuple[int, int] = (64, 64)
PART_A_VERIFY_TILES: Tuple[Tuple[int, int], ...] = ((32, 32), (64, 64), (128, 128))
PART_A_WARMUP: int = 3
PART_A_REPS: int = 10

# Part B: Associative Recall (MQAR)
MQAR_T: int = 256
MQAR_VOCAB_SIZE: int = 256
MQAR_NUM_VALUE_CLASSES: int = 64
MQAR_VALUE_OFFSET: int = 128
MQAR_D_MODEL: int = 128
MQAR_N_HEADS: int = 4
MQAR_D_HEAD: int = 32
MQAR_D_FF: int = 512
MQAR_N_LAYERS: int = 2
MQAR_WINDOW_SIZE: int = 64
MQAR_DILATED_OFFSETS: Tuple[int, ...] = tuple(range(0, 256, 4))  # 64 offsets {0,4,...,252}

MQAR_LR: float = 8e-4
MQAR_WEIGHT_DECAY: float = 0.01
MQAR_BATCH_SIZE: int = 32
MQAR_MAX_STEPS: int = 4500
MQAR_WARMUP_STEPS: int = 200
MQAR_MIN_LR_FRAC: float = 0.15
MQAR_GRAD_CLIP: float = 1.0
MQAR_CKPT_STEPS: Tuple[int, ...] = (500, 1000, 1500, 2000, 3000, 4500)
MQAR_SWEEP_LENGTHS: Tuple[int, ...] = (256, 1024, 4096, 8192)
# B3 gated linear attention: forget-gate bias at init (sigmoid(10) ~= 0.99995 retention/token,
# i.e. starts ~identical to the ELU+1 baseline). Earlier runs used 2.0 and 5.0.
B3_FORGET_BIAS_INIT: float = 10.0

# Part C: Pretrained KV Memory
PART_C_MODEL_ID: str = "Qwen/Qwen2.5-1.5B-Instruct"
KV_GROUP_SIZE: int = 64
KV_SINK_TOKENS: int = 8
KV_RECENT_TOKENS: int = 64
KV_MAX_NEW_TOKENS: int = 16
KV_BOOTSTRAP_RESAMPLES: int = 2000
KV_MICROBENCH_REPS: int = 10
KV_MICROBENCH_WARMUP: int = 3
KV_MICROBENCH_BATCHES: Tuple[int, ...] = (1, 8)
KV_MICROBENCH_LENGTHS: Tuple[int, ...] = (2048, 4096)


@dataclass
class Task2Config:
    data_root: str
    output_dir: str
    device: str = "cuda:0"
    seed: int = SEED
    parts: Tuple[str, ...] = ("A", "B", "C")
    part_c_limit: int | None = None
