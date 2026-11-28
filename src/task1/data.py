"""Dataset loaders and HellaSwag formatting utilities for Task 1."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


HELLASWAG_PROMPT_FORMAT = (
    "lm-eval hellaswag zero-shot v1: "
    'query = preprocess(activity_label + ": " + ctx_a + " " + capitalize(ctx_b)); '
    'continuation = " " + preprocess(ending); '
    "acc_norm = argmax(sum_logprob / len(preprocess(ending)))"
)


def read_jsonl_gz(path: Path) -> List[Dict[str, Any]]:
    """Read a gzip-compressed JSONL file into a list of dicts."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_source_revisions(data_root: Path) -> Dict[str, Any]:
    """Load the local Hugging Face commit lock produced by setup_data.py."""
    lock_path = data_root / "data" / "local_source_revisions.json"
    if not lock_path.exists():
        raise FileNotFoundError(
            f"Missing {lock_path}. Run `python scripts/setup_data.py --public` first."
        )
    return json.loads(lock_path.read_text(encoding="utf-8"))


def load_c4_calibration(data_root: Path) -> List[List[int]]:
    """Return the 128 x 512-token C4 calibration sequences."""
    rows = read_jsonl_gz(data_root / "data" / "public_locked" / "c4_calibration_locked.jsonl.gz")
    if len(rows) != 128:
        raise ValueError(f"Expected 128 C4 calibration rows, got {len(rows)}")
    return [r["token_ids"] for r in rows]


def load_c4_development(data_root: Path) -> List[List[int]]:
    """Return the 32 x 512-token C4 development sequences."""
    rows = read_jsonl_gz(data_root / "data" / "public_locked" / "c4_development_locked.jsonl.gz")
    if len(rows) != 32:
        raise ValueError(f"Expected 32 C4 development rows, got {len(rows)}")
    return [r["token_ids"] for r in rows]


def load_ppl_windows(data_root: Path, split_name: str) -> List[Dict[str, Any]]:
    """Load WikiText-2 test or C4 validation 50,000-scored-token windows."""
    fname = {
        "wikitext2": "wikitext2_test_windows_locked.jsonl.gz",
        "c4_val": "c4_validation_windows_locked.jsonl.gz",
    }[split_name]
    rows = read_jsonl_gz(data_root / "data" / "public_locked" / fname)
    total_scored = sum(int(r["scored_tokens"]) for r in rows)
    if total_scored != 50000:
        raise ValueError(f"{split_name}: expected 50000 scored tokens, got {total_scored}")
    return rows


def preprocess_hellaswag(text: str) -> str:
    """Standard lm-evaluation-harness HellaSwag text cleanup."""
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def format_hellaswag_example(record: Dict[str, Any]) -> Dict[str, Any]:
    """Format one locked HellaSwag record into query and 4 choice continuations."""
    ex = record["example"]
    ctx_a = ex["ctx_a"]
    ctx_b = ex["ctx_b"]
    ctx_b_cap = ctx_b[:1].upper() + ctx_b[1:] if ctx_b else ""
    ctx = f"{ctx_a} {ctx_b_cap}".strip()
    query = preprocess_hellaswag(f"{ex['activity_label']}: {ctx}")
    choices = [preprocess_hellaswag(e) for e in ex["endings"]]
    return {
        "order": int(record["order"]),
        "source_row_index": int(record["source_row_index"]),
        "gold_label": int(ex["label"]),
        "activity_label": ex["activity_label"],
        "query": query,
        "choices": choices,
    }


def load_hellaswag(data_root: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load the locked 2,000 HellaSwag validation examples (or a prefix subset)."""
    rows = read_jsonl_gz(data_root / "data" / "public_locked" / "hellaswag_val_locked.jsonl.gz")
    rows = sorted(rows, key=lambda r: int(r["order"]))
    if len(rows) != 2000:
        raise ValueError(f"Expected 2000 HellaSwag rows, got {len(rows)}")
    if limit is not None:
        rows = rows[:limit]
    return [format_hellaswag_example(r) for r in rows]
