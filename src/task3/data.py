"""Task 3 data loading, prompt formatting, training schedule and answer scoring."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .config import QUOTA_TOKENS, SCHEDULE_PERMUTATION_SEED


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gsm8k_gold(answer_text: str) -> str:
    return answer_text.split("####")[-1].strip().replace(",", "")


def load_training_prompts(data_root: Path) -> Dict[str, List[Dict[str, Any]]]:
    """500 GSM8K training questions and 300 short-form training instructions (fixed order)."""
    gsm = sorted(_read_jsonl(data_root / "data/public_locked/gsm8k_train_locked.jsonl.gz"), key=lambda r: r["order"])
    if len(gsm) != 500:
        raise ValueError(f"Expected 500 GSM8K training rows, got {len(gsm)}")
    short = _read_jsonl(data_root / "data/short_form/short_train.jsonl")
    if len(short) != 300:
        raise ValueError(f"Expected 300 short-form training rows, got {len(short)}")
    return {
        "math": [
            {"id": f"GSM8K-train-{r['order']:04d}", "source_row_index": r["source_row_index"],
             "prompt": r["example"]["question"], "gold": gsm8k_gold(r["example"]["answer"]), "domain": "math"}
            for r in gsm
        ],
        "short": [
            {"id": r["id"], "prompt": r["input"], "gold": r["answer"], "family": r["family"], "domain": "short"}
            for r in short
        ],
    }


def load_test_prompts(data_root: Path) -> List[Dict[str, Any]]:
    """The 120 held-out prompts in the course bank order: 60 GSM8K test, then 60 short-form test."""
    gsm = sorted(_read_jsonl(data_root / "data/public_locked/gsm8k_test_locked.jsonl.gz"), key=lambda r: r["order"])
    short = _read_jsonl(data_root / "data/short_form/short_test.jsonl")
    if len(gsm) != 60 or len(short) != 60:
        raise ValueError(f"Expected 60 + 60 test prompts, got {len(gsm)} + {len(short)}")
    out = [
        {"index": i, "id": f"GSM8K-{r['order']:04d}", "prompt": r["example"]["question"],
         "gold": gsm8k_gold(r["example"]["answer"]), "domain": "math", "workload": "math",
         "source_row_index": r["source_row_index"]}
        for i, r in enumerate(gsm)
    ]
    for j, r in enumerate(short):
        out.append(
            {"index": 60 + j, "id": r["id"], "prompt": r["input"], "gold": r["answer"], "domain": "short",
             "workload": "short_familiar" if r["split"] == "familiar" else "short_shifted",
             "family": r["family"]}
        )
    return out


def chat_prompt_ids(tokenizer, text: str) -> List[int]:
    """Common non-thinking assistant format: one user turn, Qwen default system prompt."""
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True
    )
    return list(ids)


def eos_ids_from(model_or_config) -> List[int]:
    gc = getattr(model_or_config, "generation_config", model_or_config)
    eos = gc.eos_token_id
    return [int(e) for e in (eos if isinstance(eos, (list, tuple)) else [eos])]


# ----------------------------------------------------------------------------------------------
# Training schedule: fixed seeded round-robin permutation per category, proportional interleave
# ----------------------------------------------------------------------------------------------

class QuotaSchedule:
    """Deterministic presentation schedule over the 800-prompt pool with per-category token quotas."""

    def __init__(self, prompts: Dict[str, List[Dict[str, Any]]], quotas: Optional[Dict[str, int]] = None,
                 perm_seed: int = SCHEDULE_PERMUTATION_SEED):
        self.prompts = prompts
        self.quotas = dict(quotas or QUOTA_TOKENS)
        rng = np.random.default_rng(perm_seed)
        self.perms = {cat: rng.permutation(len(prompts[cat])).tolist() for cat in ("math", "short")}
        self.cursor = {cat: 0 for cat in self.perms}
        self.used = {cat: 0 for cat in self.perms}

    def remaining(self, cat: str) -> int:
        return self.quotas[cat] - self.used[cat]

    def done(self) -> bool:
        return all(self.remaining(c) <= 0 for c in self.quotas)

    def next_category(self) -> str:
        """Category with the smaller consumed fraction of its own quota (ties -> math)."""
        live = [c for c in ("math", "short") if self.remaining(c) > 0]
        if not live:
            raise StopIteration
        return min(live, key=lambda c: (self.used[c] / self.quotas[c], 0 if c == "math" else 1))

    def next_prompt(self, cat: str) -> Dict[str, Any]:
        """Round-robin through the fixed permutation, reusing prompts after a category is exhausted."""
        perm = self.perms[cat]
        k = self.cursor[cat]
        self.cursor[cat] += 1
        rec = dict(self.prompts[cat][perm[k % len(perm)]])
        rec["pass_index"] = k // len(perm)
        return rec

    def consume(self, cat: str, n_tokens: int) -> int:
        """Record scored tokens; returns how many of `n_tokens` fit in the remaining quota."""
        n = min(n_tokens, self.remaining(cat))
        self.used[cat] += n
        return n

    def total_remaining(self) -> int:
        return sum(max(self.remaining(c), 0) for c in self.quotas)


# ----------------------------------------------------------------------------------------------
# Answer extraction and scoring
# ----------------------------------------------------------------------------------------------

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _last_boxed(text: str) -> Optional[str]:
    """Content of the last \\boxed{...} with balanced braces."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth = 1
    j = i
    while j < len(text) and depth > 0:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        j += 1
    return text[i : j - 1] if depth == 0 else None


def _to_number(s: str) -> Optional[float]:
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def extract_math_answer(text: str) -> Dict[str, Any]:
    """[DECISION] last \\boxed{} content if present, otherwise the last number in the response."""
    boxed = _last_boxed(text)
    if boxed is not None:
        nums = _NUM_RE.findall(boxed)
        if nums:
            return {"value": _to_number(nums[-1]), "source": "boxed"}
    nums = _NUM_RE.findall(text)
    if nums:
        return {"value": _to_number(nums[-1]), "source": "last_number"}
    return {"value": None, "source": "unextractable"}


def score_math(text: str, gold: str) -> Dict[str, Any]:
    ext = extract_math_answer(text)
    gold_v = _to_number(gold)
    correct = ext["value"] is not None and gold_v is not None and abs(ext["value"] - gold_v) < 1e-6
    return {"pred": ext["value"], "extraction": ext["source"], "correct": int(correct),
            "unextractable": int(ext["value"] is None)}


def score_short(text: str, gold: str) -> Dict[str, Any]:
    """[DECISION] correct = gold as a whole word (case-insensitive); compliant = trimmed response
    (whitespace and one trailing period removed) equals gold exactly."""
    correct = re.search(r"(?<!\w)" + re.escape(gold) + r"(?!\w)", text, flags=re.IGNORECASE) is not None
    trimmed = text.strip()
    if trimmed.endswith("."):
        trimmed = trimmed[:-1].rstrip()
    return {"correct": int(correct), "format_compliant": int(trimmed == gold)}


def output_length_bin(n: int) -> str:
    for lo, hi in ((1, 8), (9, 32), (33, 64)):
        if lo <= n <= hi:
            return f"[{lo},{hi}]"
    return ">64" if n > 64 else "0"


def subset_by_workload(prompts: Sequence[Dict[str, Any]], workload: str) -> List[Dict[str, Any]]:
    return [p for p in prompts if p["workload"] == workload]
