"""Off-policy and on-policy forward-KL distillation of a LoRA student, teacher pool, and adapter merging."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from .config import (
    GRAD_CLIP,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGETS,
    LR,
    ON_POLICY_SEED_STRIDE,
    QUOTA_TOKENS,
    RESPONSE_CAPS,
    TEACHER_POOL_SEED_BASE,
    TEMPERATURE,
    TOKENS_PER_UPDATE,
    WEIGHT_DECAY,
)
from .data import QuotaSchedule, chat_prompt_ids
from .models import count_params
from .spec_decode import target_only_generate


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ----------------------------------------------------------------------------------------------
# Frozen teacher-response pool (off-policy prefixes)
# ----------------------------------------------------------------------------------------------

def build_teacher_pool(teacher, tokenizer, prompts, eos_ids, device: torch.device) -> Dict[str, Any]:
    """Generate teacher responses following the training schedule until both quotas are covered once."""
    sched = QuotaSchedule(prompts)
    entries: List[Dict[str, Any]] = []
    _sync(device)
    t0 = time.perf_counter()
    while not sched.done():
        cat = sched.next_category()
        pr = sched.next_prompt(cat)
        idx = len(entries)
        seed = TEACHER_POOL_SEED_BASE + idx
        p_ids = chat_prompt_ids(tokenizer, pr["prompt"])
        _sync(device)
        tg = time.perf_counter()
        r = target_only_generate(teacher, p_ids, RESPONSE_CAPS[cat], eos_ids, seed, device, TEMPERATURE)
        _sync(device)
        gen_s = time.perf_counter() - tg
        n_fit = sched.consume(cat, r["n_output_tokens"])
        entries.append(
            {
                "pool_index": idx,
                "category": cat,
                "source_id": pr["id"],
                "pass_index": pr["pass_index"],
                "rollout_seed": seed,
                "prompt_ids": p_ids,
                "response_ids": r["output_ids"],
                "termination": r["stopped_by"],
                "n_tokens": r["n_output_tokens"],
                "n_within_quota": n_fit,
                "generation_s": gen_s,
            }
        )
        if (idx + 1) % 100 == 0:
            print(f"[teacher pool] {idx + 1} responses | used math={sched.used['math']} short={sched.used['short']}",
                  flush=True)
    total_s = time.perf_counter() - t0
    return {
        "entries": entries,
        "quota": dict(QUOTA_TOKENS),
        "n_responses": len(entries),
        "n_tokens_generated": sum(e["n_tokens"] for e in entries),
        "teacher_generation_s": total_s,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
    }


# ----------------------------------------------------------------------------------------------
# Distillation
# ----------------------------------------------------------------------------------------------

def make_lora_student(draft_base, seed: int):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=list(LORA_TARGETS), bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(draft_base, cfg)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()   # FP32 adapters (and FP32 optimizer states)
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    return model


def forward_kl_sum(teacher_logp: torch.Tensor, student_logits: torch.Tensor) -> torch.Tensor:
    """sum_t KL(p_T(.|h_t) || q_theta(.|h_t)) over the given positions, full vocabulary, FP32."""
    s_logq = F.log_softmax(student_logits.float(), dim=-1)
    return torch.sum(teacher_logp.exp() * (teacher_logp - s_logq))


@torch.no_grad()  # not inference_mode: these tensors are reused inside the student's autograd graph
def teacher_logprobs(teacher, prompt_ids: List[int], response: List[int], device: torch.device) -> torch.Tensor:
    """FP32 teacher log-probs [len(response), V] at every supervised response prefix."""
    n = len(response)
    inp = torch.tensor([prompt_ids + response[: n - 1]], dtype=torch.long, device=device)
    logits = teacher(input_ids=inp, use_cache=False, logits_to_keep=n).logits[0]
    return F.log_softmax(logits.float() / TEMPERATURE, dim=-1)


def train_student(
    method: str,
    seed: int,
    teacher,
    draft_base,
    tokenizer,
    prompts: Dict[str, List[Dict[str, Any]]],
    eos_ids: List[int],
    device: torch.device,
    out_dir: Path,
    teacher_pool: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train one LoRA student to the 30k math + 10k short teacher-scored token quota."""
    assert method in ("off_policy", "on_policy")
    if method == "off_policy" and teacher_pool is None:
        raise ValueError("off_policy training requires the frozen teacher pool")
    out_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    student = make_lora_student(draft_base, seed)
    lora_params = [p for n, p in student.named_parameters() if p.requires_grad]
    n_adapter = sum(p.numel() for p in lora_params)
    n_base = count_params(student.get_base_model()) - n_adapter
    student.eval()  # dropout = 0; eval mode keeps generation and training forwards identical

    opt = torch.optim.AdamW(lora_params, lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    sched = QuotaSchedule(prompts)
    total_quota = sum(QUOTA_TOKENS.values())

    presentations: List[Dict[str, Any]] = []
    updates: List[Dict[str, Any]] = []
    tokens_done = 0
    upd_acc = 0
    upd_target = 0
    upd_loss_sum = 0.0
    upd_cat_tokens = {"math": 0, "short": 0}
    t_teacher_score = 0.0
    t_rollout = 0.0
    t_train = 0.0
    pool_iter = iter(teacher_pool["entries"]) if teacher_pool is not None else None
    _sync(device)
    t_start = time.perf_counter()

    def _optimizer_step() -> None:
        nonlocal upd_acc, upd_loss_sum, upd_cat_tokens
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(lora_params, GRAD_CLIP))
        scale_before = float(scaler.get_scale())
        scaler.step(opt)
        scaler.update()
        skipped = float(scaler.get_scale()) < scale_before
        opt.zero_grad(set_to_none=True)
        updates.append(
            {
                "update": len(updates) + 1,
                "tokens_in_update": upd_acc,
                "math_tokens_in_update": upd_cat_tokens["math"],
                "short_tokens_in_update": upd_cat_tokens["short"],
                "teacher_scored_tokens_total": tokens_done,
                "loss_kl_per_token": upd_loss_sum / max(upd_acc, 1),
                "grad_norm_before_clip": gnorm,
                "grad_scale": scale_before,
                "skipped_or_overflow": bool(skipped),
                "lr": opt.param_groups[0]["lr"],
                "elapsed_s": time.perf_counter() - t_start,
            }
        )
        upd_acc = 0
        upd_loss_sum = 0.0
        upd_cat_tokens = {"math": 0, "short": 0}

    while not sched.done():
        cat = sched.next_category()
        if method == "off_policy":
            entry = next(pool_iter)
            if entry["category"] != cat:
                raise RuntimeError("Teacher pool order diverged from the training schedule")
            sched.next_prompt(cat)  # advance the round-robin cursor identically
            source_id, pass_index = entry["source_id"], entry["pass_index"]
            p_ids, response = entry["prompt_ids"], entry["response_ids"]
            rollout_seed, termination = entry["rollout_seed"], entry["termination"]
        else:
            pr = sched.next_prompt(cat)
            source_id, pass_index = pr["id"], pr["pass_index"]
            p_ids = chat_prompt_ids(tokenizer, pr["prompt"])
            rollout_seed = seed * ON_POLICY_SEED_STRIDE + len(presentations)
            _sync(device)
            tr = time.perf_counter()
            r = target_only_generate(student, p_ids, RESPONSE_CAPS[cat], eos_ids, rollout_seed, device, TEMPERATURE)
            _sync(device)
            t_rollout += time.perf_counter() - tr
            response, termination = r["output_ids"], r["stopped_by"]

        n_score = sched.consume(cat, len(response))
        scored = response[:n_score]

        _sync(device)
        ts = time.perf_counter()
        t_logp = teacher_logprobs(teacher, p_ids, scored, device)
        _sync(device)
        t_teacher_score += time.perf_counter() - ts

        _sync(device)
        tt = time.perf_counter()
        inp = torch.tensor([p_ids + scored[: n_score - 1]], dtype=torch.long, device=device)
        pos = 0
        update_ids: List[int] = []
        while pos < n_score:
            if upd_acc == 0:
                upd_target = min(TOKENS_PER_UPDATE, total_quota - tokens_done)
            k = min(upd_target - upd_acc, n_score - pos)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                s_logits = student(input_ids=inp, use_cache=False, logits_to_keep=n_score).logits[0]
            kl_sum = forward_kl_sum(t_logp[pos : pos + k], s_logits[pos : pos + k])
            scaler.scale(kl_sum / upd_target).backward()
            upd_loss_sum += float(kl_sum.detach())
            upd_acc += k
            upd_cat_tokens[cat] += k
            tokens_done += k
            pos += k
            update_ids.append(len(updates) + 1)
            if upd_acc == upd_target:
                _optimizer_step()
        _sync(device)
        t_train += time.perf_counter() - tt

        presentations.append(
            {
                "presentation": len(presentations),
                "category": cat,
                "source_id": source_id,
                "pass_index": pass_index,
                "rollout_seed": rollout_seed,
                "response_ids": response,
                "termination": termination,
                "response_tokens": len(response),
                "teacher_scored_tokens": n_score,
                "truncated_by_quota": n_score < len(response),
                "updates": sorted(set(update_ids)),
            }
        )
        if len(presentations) % 100 == 0:
            print(f"[{method} s{seed}] {len(presentations)} presentations, {tokens_done}/{total_quota} tokens, "
                  f"{len(updates)} updates", flush=True)

    if upd_acc > 0:   # cannot happen with exact quotas, kept as a guard
        _optimizer_step()
    _sync(device)
    total_s = time.perf_counter() - t_start

    adapter_dir = out_dir / "adapter"
    student.save_pretrained(str(adapter_dir))
    result = {
        "method": method,
        "seed": seed,
        "base_params": n_base,
        "adapter_trainable_params": n_adapter,
        "adapter_fraction": n_adapter / n_base,
        "quota": dict(QUOTA_TOKENS),
        "teacher_scored_tokens": tokens_done,
        "math_tokens": sched.used["math"],
        "short_tokens": sched.used["short"],
        "n_presentations": len(presentations),
        "n_updates": len(updates),
        "n_skipped_updates": sum(u["skipped_or_overflow"] for u in updates),
        "n_truncated_by_quota": sum(p["truncated_by_quota"] for p in presentations),
        "n_cap_terminated": sum(p["termination"] == "length" for p in presentations),
        "mean_response_tokens": {
            c: (sum(p["response_tokens"] for p in presentations if p["category"] == c)
                / max(1, sum(1 for p in presentations if p["category"] == c)))
            for c in ("math", "short")
        },
        "time_s": {
            "student_rollout": t_rollout,
            "teacher_scoring": t_teacher_score,
            "student_forward_backward_update": t_train,
            "total_training_loop": total_s,
            "teacher_pool_generation_shared": teacher_pool["teacher_generation_s"] if teacher_pool else 0.0,
        },
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
        "adapter_dir": str(adapter_dir),
        "updates": updates,
    }
    with open(out_dir / "presentations.jsonl", "w", encoding="utf-8") as f:
        for p in presentations:
            f.write(json.dumps(p) + "\n")
    (out_dir / "training_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# ----------------------------------------------------------------------------------------------
# Adapter merging and merged/unmerged verification
# ----------------------------------------------------------------------------------------------

@torch.inference_mode()
def merge_adapter(
    draft_base_loader, adapter_dir: Path, merged_dir: Path, verify_prompts: List[List[int]], device: torch.device
) -> Dict[str, Any]:
    """Merge a LoRA adapter into a fresh FP16 backbone; compare merged vs unmerged logits."""
    from peft import PeftModel

    base = draft_base_loader()
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir)).eval()
    unmerged = []
    for ids in verify_prompts:
        x = torch.tensor([ids], dtype=torch.long, device=device)
        unmerged.append(peft_model(input_ids=x, use_cache=False).logits[0].float())
    _sync(device)
    t0 = time.perf_counter()
    merged = peft_model.merge_and_unload()
    _sync(device)
    merge_s = time.perf_counter() - t0
    max_abs = 0.0
    max_kl = 0.0
    for ids, ref in zip(verify_prompts, unmerged):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = merged(input_ids=x, use_cache=False).logits[0].float()
        max_abs = max(max_abs, float((out - ref).abs().max()))
        lp_ref = F.log_softmax(ref, dim=-1)
        lp_out = F.log_softmax(out, dim=-1)
        max_kl = max(max_kl, float(torch.sum(lp_ref.exp() * (lp_ref - lp_out), dim=-1).max()))
    t1 = time.perf_counter()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    save_s = time.perf_counter() - t1
    del merged, peft_model, base
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir),
        "n_verify_prompts": len(verify_prompts),
        "merged_vs_unmerged_max_abs_logit_diff": max_abs,
        "merged_vs_unmerged_max_kl": max_kl,
        "merge_s": merge_s,
        "save_s": save_s,
    }
