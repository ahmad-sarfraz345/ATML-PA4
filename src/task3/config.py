"""Configuration constants for ATML PA4 Task 3: Policy Distillation and Speculative Decoding.

Decisions taken with the author (beyond the assignment text) are marked "[DECISION]".
"""

from __future__ import annotations

from typing import Dict, Tuple

SEED: int = 6304
TRAIN_SEEDS: Tuple[int, ...] = (6304, 6305)
METHODS: Tuple[str, ...] = ("off_policy", "on_policy")

TARGET_MODEL_ID: str = "Qwen/Qwen2.5-1.5B-Instruct"   # teacher and speculative target
DRAFT_MODEL_ID: str = "Qwen/Qwen2.5-0.5B-Instruct"    # initial draft / student

# Sampling (temperature-1, top-p = 1, no repetition penalty, no top-k)
TEMPERATURE: float = 1.0
TOP_P: float = 1.0

# Distillation budget
QUOTA_TOKENS: Dict[str, int] = {"math": 30_000, "short": 10_000}
RESPONSE_CAPS: Dict[str, int] = {"math": 192, "short": 32}
TOKENS_PER_UPDATE: int = 256          # [DECISION] responses are split exactly at the 256-token boundary
LR: float = 3e-4
WEIGHT_DECAY: float = 0.01
GRAD_CLIP: float = 1.0
LORA_R: int = 8
LORA_ALPHA: int = 16
LORA_DROPOUT: float = 0.0
LORA_TARGETS: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
SCHEDULE_PERMUTATION_SEED: int = 6304   # [DECISION] one fixed round-robin permutation for all runs
# [DECISION] categories interleaved proportionally: next presentation comes from the category that has
# consumed the smaller fraction of its own quota (ties -> math).
TEACHER_POOL_SEED_BASE: int = 10_000_000   # rollout seed = base + presentation index (shared pool)
ON_POLICY_SEED_STRIDE: int = 100_000       # rollout seed = train_seed * stride + presentation index

# Held-out evaluation
GAMMAS: Tuple[int, ...] = (2, 4)
EVAL_REPS: Tuple[int, ...] = (0, 1)
SPEED_MAX_NEW_TOKENS: int = 64
ANSWER_CAPS: Dict[str, int] = {"math": 512, "short": 32}
EOS_IGNORE_NUM_MATH_PROMPTS: int = 24      # [DECISION] first 24 GSM8K test prompts by manifest order
COST_CONTEXT_LENGTHS: Tuple[int, ...] = (64, 128, 256, 512)   # [DECISION]
COST_WARMUP: int = 3
COST_REPS: int = 10
SPEED_WARMUP_PROMPTS: int = 3
UNMERGED_TIMING_RUN: Tuple[str, int] = ("on_policy", 6304)    # [DECISION]
BOOTSTRAP_RESAMPLES: int = 2000

# Prefix banks: [DECISION] regenerated with our own plain temperature-1 sampler following the course
# recipe (prompts, chat template, per-prompt seeds, position-selection rule) because the course script
# fails on transformers 4.57.1 and would otherwise apply Qwen's default repetition_penalty=1.1.
BANK_MAX_NEW_TOKENS: int = 192
BANK_SEED_OFFSETS: Dict[str, int] = {
    "teacher": 0,                       # course formula: 6304 + 10007*j
    "original_draft": 123,              # course formula: 6304 + 10007*j + 123
    "exact_spec_original_gamma4": 456,
    "student_off_policy_s6304": 1001,
    "student_off_policy_s6305": 1002,
    "student_on_policy_s6304": 1003,
    "student_on_policy_s6305": 1004,
}
SPEC_BANK_GAMMA: int = 4


def bank_seed(bank: str, prompt_index: int) -> int:
    return SEED + 10007 * prompt_index + BANK_SEED_OFFSETS[bank]


def eval_seed(prompt_index: int, rep: int) -> int:
    """Paired seed shared by every draft/gamma and the adjacent target-only run."""
    return SEED + 1000 * rep + prompt_index


def answer_seed(prompt_index: int, rep: int) -> int:
    return 7_000_000 + 1000 * rep + prompt_index


def run_name(method: str, seed: int) -> str:
    return f"{method}_s{seed}"


DRAFT_NAMES: Tuple[str, ...] = ("original",) + tuple(
    run_name(m, s) for m in METHODS for s in TRAIN_SEEDS
)
