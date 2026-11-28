"""Model loading, eligible projection enumeration, and tied-weight accounting."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ELIGIBLE_PROJECTIONS, MODEL_ID


@dataclass(frozen=True)
class EligibleLayerInfo:
    """Metadata identifying one eligible projection matrix."""

    key: str
    layer_idx: int
    proj_name: str
    module_path: str
    out_features: int
    in_features: int

    @property
    def numel(self) -> int:
        return self.out_features * self.in_features


def load_base_model_and_tokenizer(
    revision: Optional[str] = None,
    device: str = "cuda:0",
):
    """Load Qwen/Qwen2.5-1.5B in FP16 with SDPA attention and eval mode."""
    kwargs = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        **kwargs,
    )
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


def enumerate_eligible_projections(model: nn.Module) -> List[Tuple[EligibleLayerInfo, nn.Linear]]:
    """Enumerate all eligible linear projections in Transformer blocks in canonical order."""
    layers = model.model.layers
    result: List[Tuple[EligibleLayerInfo, nn.Linear]] = []
    for layer_idx, block in enumerate(layers):
        mapping = [
            ("q_proj", f"model.layers.{layer_idx}.self_attn.q_proj", block.self_attn.q_proj),
            ("k_proj", f"model.layers.{layer_idx}.self_attn.k_proj", block.self_attn.k_proj),
            ("v_proj", f"model.layers.{layer_idx}.self_attn.v_proj", block.self_attn.v_proj),
            ("o_proj", f"model.layers.{layer_idx}.self_attn.o_proj", block.self_attn.o_proj),
            ("gate_proj", f"model.layers.{layer_idx}.mlp.gate_proj", block.mlp.gate_proj),
            ("up_proj", f"model.layers.{layer_idx}.mlp.up_proj", block.mlp.up_proj),
            ("down_proj", f"model.layers.{layer_idx}.mlp.down_proj", block.mlp.down_proj),
        ]
        for proj_name, mod_path, mod in mapping:
            assert proj_name in ELIGIBLE_PROJECTIONS
            assert isinstance(mod, nn.Linear), f"Expected nn.Linear at {mod_path}"
            info = EligibleLayerInfo(
                key=f"L{layer_idx:02d}.{proj_name}",
                layer_idx=layer_idx,
                proj_name=proj_name,
                module_path=mod_path,
                out_features=mod.out_features,
                in_features=mod.in_features,
            )
            result.append((info, mod))
    return result


def count_model_parameters(model: nn.Module) -> Dict[str, int]:
    """Count unique parameters, eligible parameters, excluded parameters, and tied embeddings."""
    eligible_items = enumerate_eligible_projections(model)
    eligible_weight_ptrs = {mod.weight.data_ptr() for _, mod in eligible_items}

    seen_ptrs: Dict[int, List[str]] = {}
    unique_params = 0
    eligible_params = 0
    excluded_params = 0
    fp16_unique_bytes = 0
    fp16_eligible_bytes = 0
    fp16_excluded_bytes = 0

    for name, param in model.named_parameters(remove_duplicate=False):
        ptr = param.data_ptr()
        if ptr in seen_ptrs:
            seen_ptrs[ptr].append(name)
            continue
        seen_ptrs[ptr] = [name]
        n = param.numel()
        b = n * param.element_size()
        unique_params += n
        fp16_unique_bytes += b
        if ptr in eligible_weight_ptrs and name.endswith(".weight"):
            eligible_params += n
            fp16_eligible_bytes += b
        else:
            excluded_params += n
            fp16_excluded_bytes += b

    tied_groups = [names for names in seen_ptrs.values() if len(names) > 1]
    assert eligible_params == sum(info.numel for info, _ in eligible_items)
    assert unique_params == eligible_params + excluded_params

    return {
        "num_layers": len(model.model.layers),
        "num_eligible_matrices": len(eligible_items),
        "total_unique_params": unique_params,
        "eligible_params": eligible_params,
        "excluded_params": excluded_params,
        "fp16_unique_bytes": fp16_unique_bytes,
        "fp16_eligible_bytes": fp16_eligible_bytes,
        "fp16_excluded_bytes": fp16_excluded_bytes,
        "tied_parameter_groups": tied_groups,
    }


def snapshot_layers_state(model: nn.Module) -> "OrderedDict[str, torch.Tensor]":
    """Snapshot all Transformer block parameters to CPU FP16 for exact restoration."""
    snap: OrderedDict[str, torch.Tensor] = OrderedDict()
    for name, param in model.model.layers.named_parameters():
        snap[name] = param.detach().to("cpu", dtype=torch.float16).clone()
    return snap


def restore_layers_state(model: nn.Module, snap: "OrderedDict[str, torch.Tensor]") -> None:
    """Restore all Transformer block parameters and remove any AWQ input-scale buffers/hooks."""
    # Remove any registered AWQ input-scale hooks/attributes on linear layers
    for _, mod in enumerate_eligible_projections(model):
        if hasattr(mod, "_awq_hook_handle") and mod._awq_hook_handle is not None:
            mod._awq_hook_handle.remove()
            mod._awq_hook_handle = None
        if hasattr(mod, "_awq_inv_scale"):
            delattr(mod, "_awq_inv_scale")

    with torch.no_grad():
        for name, param in model.model.layers.named_parameters():
            param.copy_(snap[name].to(device=param.device, dtype=param.dtype))


def attach_input_scale_hook(mod: nn.Linear, inv_scale: torch.Tensor) -> None:
    """Attach an FP16 per-input-channel compensating scale hook to an eligible linear layer."""
    if hasattr(mod, "_awq_hook_handle") and mod._awq_hook_handle is not None:
        mod._awq_hook_handle.remove()
    buf = inv_scale.detach().to(device=mod.weight.device, dtype=torch.float16).view(1, 1, -1)
    mod._awq_inv_scale = buf

    def _pre_hook(_module, args):
        x = args[0]
        # Handle 2D [N, C] or 3D [B, T, C] inputs uniformly
        s = mod._awq_inv_scale.view(*([1] * (x.ndim - 1)), -1)
        return (x * s,) + args[1:]

    mod._awq_hook_handle = mod.register_forward_pre_hook(_pre_hook)
