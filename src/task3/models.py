"""Model loading helpers for Task 3 (pinned revisions, FP16, SDPA, frozen weights)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from .config import DRAFT_MODEL_ID, TARGET_MODEL_ID


def load_revisions(data_root: Path) -> Dict[str, Any]:
    path = Path(data_root) / "data" / "local_source_revisions.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run `python scripts/setup_data.py --public` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _load(model_id_or_path: str, revision: Optional[str], device: torch.device):
    from transformers import AutoModelForCausalLM

    kwargs = {"revision": revision} if revision else {}
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_path, dtype=torch.float16, attn_implementation="sdpa", **kwargs
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_target(revisions: Dict[str, Any], device: torch.device):
    return _load(TARGET_MODEL_ID, revisions["revisions"].get("model_target"), device)


def load_draft(revisions: Dict[str, Any], device: torch.device):
    return _load(DRAFT_MODEL_ID, revisions["revisions"].get("model_draft"), device)


def load_merged(path: Path, device: torch.device):
    return _load(str(path), None, device)


def load_tokenizer(revisions: Dict[str, Any], which: str = "target"):
    from transformers import AutoTokenizer

    mid, key = (TARGET_MODEL_ID, "model_target") if which == "target" else (DRAFT_MODEL_ID, "model_draft")
    rev = revisions["revisions"].get(key)
    return AutoTokenizer.from_pretrained(mid, use_fast=True, **({"revision": rev} if rev else {}))


def count_params(model) -> int:
    seen = set()
    total = 0
    for p in model.parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        total += p.numel()
    return total
