"""Part B: Multi-Query Associative Recall (MQAR) models, training, controls, and sweeps."""

from __future__ import annotations

import gzip
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    B3_FORGET_BIAS_INIT,
    MQAR_BATCH_SIZE,
    MQAR_CKPT_STEPS,
    MQAR_D_FF,
    MQAR_D_HEAD,
    MQAR_D_MODEL,
    MQAR_DILATED_OFFSETS,
    MQAR_GRAD_CLIP,
    MQAR_LR,
    MQAR_MAX_STEPS,
    MQAR_MIN_LR_FRAC,
    MQAR_N_HEADS,
    MQAR_N_LAYERS,
    MQAR_NUM_VALUE_CLASSES,
    MQAR_SEEDS,
    MQAR_SWEEP_LENGTHS,
    MQAR_T,
    MQAR_VALUE_OFFSET,
    MQAR_VOCAB_SIZE,
    MQAR_WARMUP_STEPS,
    MQAR_WEIGHT_DECAY,
    MQAR_WINDOW_SIZE,
    SEED,
)


def load_mqar_generator_module(data_root: Path):
    """Dynamically load scripts/mqar_generator.py from atml-pa4-datasets."""
    gen_path = data_root / "scripts" / "mqar_generator.py"
    spec = importlib.util.spec_from_file_location("pa4_mqar_generator", gen_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pa4_mqar_generator"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_mqar_split(path: Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def verify_mqar_generator(data_root: Path) -> Dict[str, Any]:
    """Verify MQAR generator invariants across sample and frozen test/dev splits."""
    gen = load_mqar_generator_module(data_root)
    test_rows = load_mqar_split(data_root / "data" / "mqar" / "mqar_test.jsonl.gz")
    dev_rows = load_mqar_split(data_root / "data" / "mqar" / "mqar_development.jsonl.gz")
    for row in test_rows:
        gen.validate(row)
    for row in dev_rows:
        gen.validate(row)
    # Check deterministic reproduction on a sample from each cell
    for regime in ("near", "far", "mixed"):
        for k in (4, 8, 16):
            sample = gen.make_example("train", k, regime, 0)
            gen.validate(sample)
    return {
        "test_rows": len(test_rows),
        "dev_rows": len(dev_rows),
        "invariant_checks_passed": True,
    }


def _sinusoidal_pos_emb(max_len: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def build_sparse_mask(mode: str, T: int, device: torch.device) -> torch.Tensor:
    """Build boolean attention mask [1, H, T, T] (True = allowed) for dense/window/local_dilated."""
    idx = torch.arange(T, device=device)
    diff = idx[:, None] - idx[None, :]  # i - j
    causal = diff >= 0

    if mode == "dense":
        return causal.unsqueeze(0).unsqueeze(0).expand(1, MQAR_N_HEADS, T, T)
    if mode == "window":
        m = causal & (diff < MQAR_WINDOW_SIZE)
        return m.unsqueeze(0).unsqueeze(0).expand(1, MQAR_N_HEADS, T, T)
    if mode == "local_dilated":
        local_m = causal & (diff < MQAR_WINDOW_SIZE)
        # Dilated offsets {0, 4, 8, ..., 252}: diff % 4 == 0 and diff <= 252
        dilated_m = causal & ((diff % 4) == 0) & (diff <= MQAR_DILATED_OFFSETS[-1])
        mask = torch.stack([local_m, local_m, dilated_m, dilated_m], dim=0).unsqueeze(0)
        return mask
    raise ValueError(f"Mask not applicable to mode={mode}")


def elu_linear_attention_parallel(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Exact causal ELU+1 linear attention via cumulative sums [B, H, T, D]."""
    phi_q = F.elu(q) + 1.0
    phi_k = F.elu(k) + 1.0
    # kv: [B, H, T, D_k, D_v]
    kv = phi_k.unsqueeze(-1) * v.unsqueeze(-2)
    s_t = torch.cumsum(kv, dim=2)
    z_t = torch.cumsum(phi_k, dim=2)
    num = torch.einsum("bhtd,bhtdv->bhtv", phi_q, s_t)
    den = torch.sum(phi_q * z_t, dim=-1, keepdim=True).clamp(min=eps)
    return num / den


def elu_linear_attention_chunked(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, chunk_size: int = 64, eps: float = 1e-6
) -> torch.Tensor:
    """Exact chunked causal ELU+1 linear attention keeping persistent state at O(B*H*D*D)."""
    B, H, T, D = q.shape
    phi_q = F.elu(q) + 1.0
    phi_k = F.elu(k) + 1.0

    state = torch.zeros((B, H, D, D), device=q.device, dtype=q.dtype)
    z_state = torch.zeros((B, H, D), device=q.device, dtype=q.dtype)
    outs: List[torch.Tensor] = []

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        qc = phi_q[:, :, start:end, :]
        kc = phi_k[:, :, start:end, :]
        vc = v[:, :, start:end, :]
        c_len = end - start

        # Within-chunk causal linear attention
        scores = torch.matmul(qc, kc.transpose(-1, -2))
        causal = torch.tril(torch.ones((c_len, c_len), device=q.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal, 0.0)
        num_intra = torch.matmul(scores, vc)
        k_cumsum = torch.cumsum(kc, dim=2)
        den_intra = torch.sum(qc * k_cumsum, dim=-1, keepdim=True)

        # Inter-chunk contribution from persistent state
        num_inter = torch.matmul(qc, state)
        den_inter = torch.einsum("bhcd,bhd->bhc", qc, z_state).unsqueeze(-1)

        outs.append((num_intra + num_inter) / (den_intra + den_inter + eps))

        # Update persistent state once per chunk
        state = state + torch.matmul(kc.transpose(-1, -2), vc)
        z_state = z_state + kc.sum(dim=2)

    return torch.cat(outs, dim=2)


def gated_elu_linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 16,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact chunked causal input/forget-gated ELU+1 linear attention (B3 intervention).

    Recurrence: S_t = alpha_t * S_{t-1} + beta_t * phi(k_t) v_t^T,
                z_t = alpha_t * z_{t-1} + beta_t * phi(k_t).
    alpha, beta have shape [B, H, T, 1].
    """
    B, H, T, D = q.shape
    assert T % chunk_size == 0, f"T={T} must be divisible by chunk_size={chunk_size}"
    n_chunks = T // chunk_size

    phi_q = (F.elu(q) + 1.0).float()
    phi_k = (F.elu(k) + 1.0).float()
    v_f = v.float()
    alpha_f = alpha.float().clamp(min=1e-5, max=1.0)
    beta_f = beta.float()

    # Reshape into [B, H, N_c, C, ...]
    qc = phi_q.view(B, H, n_chunks, chunk_size, D)
    kc = (phi_k * beta_f).view(B, H, n_chunks, chunk_size, D)
    vc = v_f.view(B, H, n_chunks, chunk_size, D)
    log_a = torch.log(alpha_f.squeeze(-1)).view(B, H, n_chunks, chunk_size)

    cum_log_a = torch.cumsum(log_a, dim=-1)  # [B, H, N_c, C]
    # Within-chunk decay matrix: exp(cum_log_a[i] - cum_log_a[j]) for j <= i
    diff_log = cum_log_a.unsqueeze(-1) - cum_log_a.unsqueeze(-2)  # [B, H, N_c, C, C]
    causal = torch.tril(torch.ones((chunk_size, chunk_size), device=q.device, dtype=torch.bool))
    decay_mat = torch.exp(diff_log.masked_fill(~causal, -1e9)) * causal

    intra_scores = torch.matmul(qc, kc.transpose(-1, -2)) * decay_mat
    num_intra = torch.matmul(intra_scores, vc)
    den_intra = torch.matmul(intra_scores, torch.ones((B, H, n_chunks, chunk_size, 1), device=q.device))

    # End-of-chunk decay to carry state across chunks
    chunk_end_decay = torch.exp(cum_log_a[:, :, :, -1:])  # [B, H, N_c, 1]
    to_end_decay = torch.exp(cum_log_a[:, :, :, -1:] - cum_log_a)  # [B, H, N_c, C]
    kc_end = kc * to_end_decay.unsqueeze(-1)
    chunk_S = torch.matmul(kc_end.transpose(-1, -2), vc)  # [B, H, N_c, D, D]
    chunk_z = kc_end.sum(dim=-2)  # [B, H, N_c, D]

    from_start_decay = torch.exp(cum_log_a)  # [B, H, N_c, C]
    state = torch.zeros((B, H, D, D), device=q.device, dtype=torch.float32)
    z_state = torch.zeros((B, H, D), device=q.device, dtype=torch.float32)

    inter_nums = []
    inter_dens = []
    for c_idx in range(n_chunks):
        q_scaled = qc[:, :, c_idx] * from_start_decay[:, :, c_idx].unsqueeze(-1)
        inter_nums.append(torch.matmul(q_scaled, state))
        inter_dens.append(torch.einsum("bhcd,bhd->bhc", q_scaled, z_state).unsqueeze(-1))

        d_c = chunk_end_decay[:, :, c_idx].unsqueeze(-1)
        state = state * d_c + chunk_S[:, :, c_idx]
        z_state = z_state * chunk_end_decay[:, :, c_idx] + chunk_z[:, :, c_idx]

    num_inter = torch.stack(inter_nums, dim=2)
    den_inter = torch.stack(inter_dens, dim=2)
    out = (num_intra + num_inter) / (den_intra + den_inter + eps)
    return out.view(B, H, T, D).to(q.dtype)


class MQARAttention(nn.Module):
    """Multi-head attention supporting dense, window, linear_elu, local_dilated, and gated_linear."""

    def __init__(self, attn_mode: str, d_model: int = MQAR_D_MODEL, n_heads: int = MQAR_N_HEADS):
        super().__init__()
        self.attn_mode = attn_mode
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        if attn_mode == "gated_linear":
            # Selective forget (alpha) and input write (beta) gates (~0.47% params, identical state size)
            self.gate_alpha = nn.Linear(d_model, n_heads, bias=True)
            self.gate_beta = nn.Linear(d_model, n_heads, bias=True)
            # Forget-gate bias B3_FORGET_BIAS_INIT = 10 -> sigmoid(10) ~= 0.99995 retention per token
            # (~99% over the max MQAR distance of ~250), so at initialization B3 is almost exactly the
            # ELU+1 baseline (a near-constant write gate cancels between numerator and denominator)
            # and can only learn to forget. Earlier runs: bias 2.0 (0.88/token, ~1e-7 after 128
            # tokens) and bias 5.0 (0.993/token) both stayed on the 1/K plateau for all seeds.
            nn.init.constant_(self.gate_alpha.bias, B3_FORGET_BIAS_INIT)
            nn.init.constant_(self.gate_beta.bias, 0.0)

        self._mask_cache: Dict[Tuple[str, int, str], torch.Tensor] = {}

    def _get_mask(self, mode: str, T: int, device: torch.device) -> torch.Tensor:
        key = (mode, T, str(device))
        if key not in self._mask_cache:
            self._mask_cache[key] = build_sparse_mask(mode, T, device)
        return self._mask_cache[key]

    def forward(self, x: torch.Tensor, override_mode: Optional[str] = None) -> torch.Tensor:
        B, T, D = x.shape
        mode = override_mode or self.attn_mode

        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        if mode in ("dense", "window", "local_dilated"):
            mask = self._get_mask(mode, T, x.device)
            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)
            scores = scores.masked_fill(~mask, float("-inf"))
            probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
            out = torch.matmul(probs, v)
        elif mode == "linear_elu":
            out = elu_linear_attention_parallel(q, k, v)
        elif mode == "gated_linear":
            alpha = torch.sigmoid(self.gate_alpha(x)).transpose(1, 2).unsqueeze(-1)
            beta = torch.sigmoid(self.gate_beta(x)).transpose(1, 2).unsqueeze(-1)
            out = gated_elu_linear_attention(q, k, v, alpha, beta, chunk_size=16)
        else:
            raise ValueError(f"Unknown attention mode: {mode}")

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out)


class MQARBlock(nn.Module):
    """Pre-norm Transformer block with 4x MLP."""

    def __init__(self, attn_mode: str, d_model: int = MQAR_D_MODEL, n_heads: int = MQAR_N_HEADS):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MQARAttention(attn_mode, d_model=d_model, n_heads=n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, override_mode: Optional[str] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), override_mode=override_mode)
        x = x + self.mlp(self.norm2(x))
        return x


class MQARTransformer(nn.Module):
    """Two-layer decoder-only Transformer for query-position MQAR classification (64 value classes)."""

    def __init__(self, attn_mode: str, max_len: int = MQAR_T):
        super().__init__()
        self.attn_mode = attn_mode
        self.tok_emb = nn.Embedding(MQAR_VOCAB_SIZE, MQAR_D_MODEL)
        self.register_buffer("pos_emb", _sinusoidal_pos_emb(max_len, MQAR_D_MODEL), persistent=False)
        self.blocks = nn.ModuleList([MQARBlock(attn_mode) for _ in range(MQAR_N_LAYERS)])
        self.norm_f = nn.LayerNorm(MQAR_D_MODEL)
        self.head = nn.Linear(MQAR_D_MODEL, MQAR_NUM_VALUE_CLASSES, bias=False)

    def forward(self, input_ids: torch.Tensor, override_mode: Optional[str] = None) -> torch.Tensor:
        T = input_ids.shape[1]
        if T > self.pos_emb.shape[0]:
            pos = _sinusoidal_pos_emb(T, MQAR_D_MODEL).to(device=input_ids.device, dtype=self.tok_emb.weight.dtype)
        else:
            pos = self.pos_emb[:T].to(dtype=self.tok_emb.weight.dtype)
        x = self.tok_emb(input_ids) + pos.unsqueeze(0)
        for blk in self.blocks:
            x = blk(x, override_mode=override_mode)
        return self.head(self.norm_f(x))


def build_training_tensor_pool(
    gen_mod, k: int, regime: str, total_examples: int = MQAR_MAX_STEPS * MQAR_BATCH_SIZE
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically materialize `total_examples` training sequences into compact uint8 tensors."""
    tokens = np.empty((total_examples, MQAR_T), dtype=np.uint8)
    q_pos = np.empty((total_examples, k), dtype=np.int64)
    labels = np.empty((total_examples, k), dtype=np.int64)
    for idx in range(total_examples):
        ex = gen_mod.make_example("train", k, regime, idx)
        tokens[idx] = ex["tokens"]
        q_pos[idx] = ex["query_positions"]
        labels[idx] = [a - MQAR_VALUE_OFFSET for a in ex["answer_ids"]]
    return torch.from_numpy(tokens), torch.from_numpy(q_pos), torch.from_numpy(labels)


@torch.inference_mode()
def evaluate_mqar_rows(
    model: MQARTransformer,
    rows: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 128,
    override_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate MQAR accuracy and NLL overall, by regime, by distance bin, and by offset % 4."""
    model.eval()
    tokens = torch.tensor([r["tokens"] for r in rows], dtype=torch.long)
    q_pos = torch.tensor([r["query_positions"] for r in rows], dtype=torch.long)
    answers = torch.tensor([[a - MQAR_VALUE_OFFSET for a in r["answer_ids"]] for r in rows], dtype=torch.long)
    dists = np.array([r["distances"] for r in rows], dtype=np.int64)
    regimes = [r["regime"] for r in rows]

    all_correct = np.zeros_like(dists, dtype=np.int64)
    total_nll = 0.0
    total_q = 0

    for start in range(0, len(rows), batch_size):
        end = min(start + batch_size, len(rows))
        x = tokens[start:end].to(device)
        qp = q_pos[start:end].to(device)
        y = answers[start:end].to(device)

        logits = model(x, override_mode=override_mode)  # [B, T, 64]
        b_idx = torch.arange(end - start, device=device).unsqueeze(1)
        q_logits = logits[b_idx, qp]  # [B, K, 64]
        loss_sum = F.cross_entropy(q_logits.reshape(-1, MQAR_NUM_VALUE_CLASSES), y.reshape(-1), reduction="sum")
        total_nll += float(loss_sum.item())
        total_q += y.numel()
        preds = torch.argmax(q_logits, dim=-1)
        all_correct[start:end] = (preds == y).cpu().numpy()

    by_regime: Dict[str, Dict[str, Any]] = {}
    for reg in ("near", "far", "mixed"):
        mask = np.array([r == reg for r in regimes])
        if mask.any():
            sub = all_correct[mask]
            by_regime[reg] = {"n_queries": int(sub.size), "accuracy": float(sub.mean())}

    bins = [(0, 32), (32, 64), (64, 128), (128, 256)]
    by_bin: Dict[str, Dict[str, Any]] = {}
    for lo, hi in bins:
        m = (dists >= lo) & (dists < hi)
        if m.any():
            by_bin[f"[{lo},{hi})"] = {"n_queries": int(m.sum()), "accuracy": float(all_correct[m].mean())}

    div4 = (dists % 4) == 0
    nondiv4 = ~div4
    return {
        "n_sequences": len(rows),
        "n_queries": total_q,
        "mean_nll": total_nll / max(total_q, 1),
        "overall_accuracy": float(all_correct.mean()),
        "by_regime": by_regime,
        "by_distance_bin": by_bin,
        "offset_div4_accuracy": float(all_correct[div4].mean()) if div4.any() else None,
        "offset_nondiv4_accuracy": float(all_correct[nondiv4].mean()) if nondiv4.any() else None,
    }


def _lr_multiplier(step: int) -> float:
    if step < MQAR_WARMUP_STEPS:
        return float(step + 1) / float(MQAR_WARMUP_STEPS)
    progress = float(step - MQAR_WARMUP_STEPS) / float(max(MQAR_MAX_STEPS - MQAR_WARMUP_STEPS, 1))
    return 1.0 - (1.0 - MQAR_MIN_LR_FRAC) * min(max(progress, 0.0), 1.0)


def train_and_eval_mqar_run(
    attn_mode: str,
    k: int,
    train_regime: str,
    seed: int,
    train_pool: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    dev_rows_k: List[Dict[str, Any]],
    test_rows_k: List[Dict[str, Any]],
    device: str = "cuda:0",
    also_eval_window_test: bool = False,
) -> Dict[str, Any]:
    """Train one MQAR model for 4,500 steps and evaluate learning curves & final test splits."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = MQARTransformer(attn_mode=attn_mode).to(dev)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=MQAR_LR, weight_decay=MQAR_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_multiplier)

    tokens_pool, qpos_pool, labels_pool = train_pool
    learning_curve: List[Dict[str, Any]] = []
    best_dev_acc = -1.0
    best_dev_step = 4500
    best_dev_state = None

    t0 = time.perf_counter()
    for step in range(1, MQAR_MAX_STEPS + 1):
        model.train()
        s = (step - 1) * MQAR_BATCH_SIZE
        e = s + MQAR_BATCH_SIZE
        x = tokens_pool[s:e].to(dev, dtype=torch.long)
        qp = qpos_pool[s:e].to(dev)
        y = labels_pool[s:e].to(dev)

        logits = model(x)
        b_idx = torch.arange(MQAR_BATCH_SIZE, device=dev).unsqueeze(1)
        q_logits = logits[b_idx, qp]
        loss = F.cross_entropy(q_logits.reshape(-1, MQAR_NUM_VALUE_CLASSES), y.reshape(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MQAR_GRAD_CLIP)
        optimizer.step()
        scheduler.step()

        if step in MQAR_CKPT_STEPS:
            dev_res = evaluate_mqar_rows(model, dev_rows_k, dev)
            entry = {
                "step": step,
                "train_loss": float(loss.item()),
                "lr": float(scheduler.get_last_lr()[0]),
                "dev_overall_accuracy": dev_res["overall_accuracy"],
                "dev_mean_nll": dev_res["mean_nll"],
                "dev_by_regime": dev_res["by_regime"],
            }
            learning_curve.append(entry)
            if attn_mode == "gated_linear" and dev_res["overall_accuracy"] > best_dev_acc:
                best_dev_acc = dev_res["overall_accuracy"]
                best_dev_step = step
                best_dev_state = {k_p: v_p.detach().cpu().clone() for k_p, v_p in model.state_dict().items()}

    train_time_s = time.perf_counter() - t0
    final_test = evaluate_mqar_rows(model, test_rows_k, dev)

    isolation_window_test = None
    if also_eval_window_test:
        isolation_window_test = evaluate_mqar_rows(model, test_rows_k, dev, override_mode="window")

    b3_dev_selected_test = None
    if attn_mode == "gated_linear" and best_dev_state is not None:
        if best_dev_step != MQAR_MAX_STEPS:
            model.load_state_dict({k_p: v_p.to(dev) for k_p, v_p in best_dev_state.items()})
            b3_dev_selected_test = evaluate_mqar_rows(model, test_rows_k, dev)

    del model, optimizer
    torch.cuda.empty_cache()

    return {
        "attn_mode": attn_mode,
        "K": k,
        "train_regime": train_regime,
        "seed": seed,
        "param_count": param_count,
        "chance_label_space": 1.0 / MQAR_NUM_VALUE_CLASSES,
        "chance_in_example": 1.0 / float(k),
        "train_time_s": train_time_s,
        "learning_curve": learning_curve,
        "final_test": final_test,
        "isolation_window_test": isolation_window_test,
        "b3_dev_selected_step": best_dev_step if attn_mode == "gated_linear" else None,
        "b3_dev_selected_test": b3_dev_selected_test,
    }


def compute_theoretical_costs_t256() -> Dict[str, Any]:
    """Compute theoretical causal attention pair counts and per-layer state bytes at T=256."""
    T = MQAR_T
    H = MQAR_N_HEADS
    D = MQAR_D_HEAD
    dense_pairs_per_head = T * (T + 1) // 2  # 32,896
    window_pairs_per_head = sum(min(i + 1, MQAR_WINDOW_SIZE) for i in range(T))  # 14,368
    dilated_pairs_per_head = sum(len(range(0, min(i + 1, 256), 4)) for i in range(T))
    return {
        "T": T,
        "H": H,
        "d_head": D,
        "dense": {
            "total_attention_pairs_per_layer": H * dense_pairs_per_head,
            "kv_cache_state_bytes_per_layer_fp32": 2 * H * T * D * 4,
        },
        "window_64": {
            "total_attention_pairs_per_layer": H * window_pairs_per_head,
            "kv_cache_state_bytes_per_layer_fp32": 2 * H * MQAR_WINDOW_SIZE * D * 4,
        },
        "local_dilated": {
            "total_attention_pairs_per_layer": 2 * window_pairs_per_head + 2 * dilated_pairs_per_head,
            "kv_cache_state_bytes_per_layer_fp32": 2 * H * T * D * 4,
        },
        "linear_elu": {
            "recurrent_state_bytes_per_layer_fp32": H * (D * D + D) * 4,
            "parallel_cumsum_tensor_bytes_per_layer_fp32": H * T * (D * D + D) * 4,
        },
        "gated_linear": {
            "recurrent_state_bytes_per_layer_fp32": H * (D * D + D) * 4,
            "note": "Exact 1:1 persistent state-byte match with linear_elu (16,896 B/layer FP32).",
        },
    }


@torch.inference_mode()
def run_mqar_inference_sweep(device: str = "cuda:0") -> List[Dict[str, Any]]:
    """Forward-only inference sweep at T in {256, 1024, 4096, 8192} isolating kernel cost."""
    dev = torch.device(device)
    B, H, D = 2, MQAR_N_HEADS, MQAR_D_HEAD
    modes = ("dense", "window", "local_dilated", "linear_elu_cumsum", "linear_elu_chunked", "gated_linear")
    rows: List[Dict[str, Any]] = []

    for T in MQAR_SWEEP_LENGTHS:
        torch.manual_seed(SEED + T)
        x = torch.randn((B, T, MQAR_D_MODEL), device=dev, dtype=torch.float32)
        for m in modes:
            base_mode = "linear_elu" if m.startswith("linear_elu") else m
            blk = MQARBlock(base_mode).to(dev).eval()
            torch.cuda.empty_cache()
            try:
                def _run():
                    if m == "linear_elu_chunked":
                        q = blk.attn.q_proj(x).view(B, T, H, D).transpose(1, 2)
                        k = blk.attn.k_proj(x).view(B, T, H, D).transpose(1, 2)
                        v = blk.attn.v_proj(x).view(B, T, H, D).transpose(1, 2)
                        _ = elu_linear_attention_chunked(q, k, v, chunk_size=64)
                    else:
                        _ = blk(x)

                for _ in range(3):
                    _run()
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
                ts = []
                for _ in range(10):
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    _run()
                    torch.cuda.synchronize(dev)
                    t1 = time.perf_counter()
                    ts.append((t1 - t0) * 1000.0)
                rows.append(
                    {
                        "T": T,
                        "mode": m,
                        "status": "ok",
                        "mean_ms": float(np.mean(ts)),
                        "std_ms": float(np.std(ts, ddof=1)),
                        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(dev)),
                    }
                )
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                rows.append({"T": T, "mode": m, "status": "oom", "error": str(exc)})
            del blk
            torch.cuda.empty_cache()
    return rows


def run_part_b(data_root: Path, device: str = "cuda:0") -> Dict[str, Any]:
    """Run all Part B experiments (B1, B2, B3), verification, and inference sweep."""
    gen_mod = load_mqar_generator_module(data_root)
    verification = verify_mqar_generator(data_root)
    dev_all = load_mqar_split(data_root / "data" / "mqar" / "mqar_development.jsonl.gz")
    test_all = load_mqar_split(data_root / "data" / "mqar" / "mqar_test.jsonl.gz")

    dev_by_k = {k: [r for r in dev_all if r["K"] == k] for k in (4, 8, 16)}
    test_by_k = {k: [r for r in test_all if r["K"] == k] for k in (4, 8, 16)}

    # Specify the exact matrix of (attn_mode, K, train_regime, also_eval_window_test)
    specs = [
        # B1 dense baselines
        ("dense", 4, "mixed", True),
        ("dense", 8, "mixed", True),
        ("dense", 16, "mixed", True),
        ("dense", 16, "near", True),
        # B1 sliding window baselines
        ("window", 4, "near", False),
        ("window", 8, "near", False),
        ("window", 16, "near", False),
        ("window", 16, "mixed", False),
        # B2 ELU+1 linear attention
        ("linear_elu", 4, "mixed", False),
        ("linear_elu", 8, "mixed", False),
        ("linear_elu", 16, "mixed", False),
        # B2 mixed local/dilated sparse
        ("local_dilated", 4, "mixed", False),
        ("local_dilated", 16, "mixed", False),
        # B3 controlled intervention (K=16 mixed)
        ("gated_linear", 16, "mixed", False),
    ]

    # Cache deterministic training pools per (K, regime)
    needed_pools = sorted({(k, reg) for _, k, reg, _ in specs})
    pools = {}
    for k, reg in needed_pools:
        print(f"[Part B] Generating deterministic training pool K={k}, regime={reg}...", flush=True)
        pools[(k, reg)] = build_training_tensor_pool(gen_mod, k, reg)

    runs: List[Dict[str, Any]] = []
    for attn_mode, k, reg, iso in specs:
        for seed in MQAR_SEEDS:
            res = train_and_eval_mqar_run(
                attn_mode=attn_mode,
                k=k,
                train_regime=reg,
                seed=seed,
                train_pool=pools[(k, reg)],
                dev_rows_k=dev_by_k[k],
                test_rows_k=test_by_k[k],
                device=device,
                also_eval_window_test=iso,
            )
            runs.append(res)
            ft = res["final_test"]["by_regime"]
            print(
                f"[Part B] {attn_mode:13s} K={k:2d} train={reg:5s} seed={seed} | "
                f"near={ft['near']['accuracy']:.3f} far={ft['far']['accuracy']:.3f} mixed={ft['mixed']['accuracy']:.3f} "
                f"({res['train_time_s']:.1f}s)",
                flush=True,
            )

    del pools
    theo = compute_theoretical_costs_t256()
    sweep = run_mqar_inference_sweep(device=device)

    return {
        "verification": verification,
        "theoretical_costs_t256": theo,
        "b3_intervention_spec": {
            "name": "gated_linear",
            "description": "Per-head input-gated forget/write linear attention (S_t = alpha_t S_{t-1} + beta_t phi(k_t) v_t^T)",
            "hypothesis": "Suppressing filler writes via learned beta_t and controlled decay alpha_t reduces associative interference in the 32x32 recurrent state at K=16 while preserving exact state-byte parity with linear_elu.",
            "forget_gate_bias_init": B3_FORGET_BIAS_INIT,
            "previous_initializations_tried": [2.0, 5.0],
            "dev_selection_rule": "Evaluate on mqar_development at checkpoints {500,1000,1500,2000,3000,4500} and keep highest-dev-accuracy checkpoint if different from 4500.",
        },
        "runs": runs,
        "inference_sweep": sweep,
    }
