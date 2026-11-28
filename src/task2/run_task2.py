"""End-to-end orchestrator for ATML PA4 Task 2: Attention and Context Memory."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import huggingface_hub
import numpy as np
import torch
import transformers

from src.task1.data import load_source_revisions
from .config import SEED, Task2Config
from .part_a_attention import run_part_a_benchmarks
from .part_b_mqar import run_part_b
from .part_c_kv_cache import run_part_c


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def collect_environment_info(device: str, revisions_obj: Dict[str, Any]) -> Dict[str, Any]:
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append(
                {
                    "index": i,
                    "name": props.name,
                    "total_memory_bytes": int(props.total_memory),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "huggingface_hub_version": huggingface_hub.__version__,
        "active_device": device,
        "gpus": gpus,
        "seed": SEED,
        "source_revisions": revisions_obj,
    }


def _write_part_b_summary_csv(path: Path, part_b_res: Dict[str, Any]) -> None:
    fieldnames = [
        "attn_mode",
        "K",
        "train_regime",
        "seed",
        "param_count",
        "near_acc",
        "far_acc",
        "mixed_acc",
        "overall_acc",
        "bin_0_32",
        "bin_32_64",
        "bin_64_128",
        "bin_128_256",
        "offset_div4_acc",
        "offset_nondiv4_acc",
        "train_time_s",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in part_b_res["runs"]:
            ft = r["final_test"]
            reg = ft["by_regime"]
            bins = ft["by_distance_bin"]
            w.writerow(
                {
                    "attn_mode": r["attn_mode"],
                    "K": r["K"],
                    "train_regime": r["train_regime"],
                    "seed": r["seed"],
                    "param_count": r["param_count"],
                    "near_acc": round(reg["near"]["accuracy"], 6),
                    "far_acc": round(reg["far"]["accuracy"], 6),
                    "mixed_acc": round(reg["mixed"]["accuracy"], 6),
                    "overall_acc": round(ft["overall_accuracy"], 6),
                    "bin_0_32": round(bins.get("[0,32)", {}).get("accuracy", -1.0), 6),
                    "bin_32_64": round(bins.get("[32,64)", {}).get("accuracy", -1.0), 6),
                    "bin_64_128": round(bins.get("[64,128)", {}).get("accuracy", -1.0), 6),
                    "bin_128_256": round(bins.get("[128,256)", {}).get("accuracy", -1.0), 6),
                    "offset_div4_acc": round(ft["offset_div4_accuracy"] or -1.0, 6),
                    "offset_nondiv4_acc": round(ft["offset_nondiv4_accuracy"] or -1.0, 6),
                    "train_time_s": round(r["train_time_s"], 3),
                }
            )


def _write_part_c_summary_csv(path: Path, part_c_res: Dict[str, Any]) -> None:
    fieldnames = [
        "policy",
        "n_prompts",
        "unconditional_accuracy",
        "conditional_accuracy_on_fp16_correct",
        "mean_ref_answer_nll",
        "mean_post_prefill_kl",
        "mean_evidence_retained_frac",
        "mean_k_recon_rel_l2",
        "mean_v_recon_rel_l2",
        "mean_realized_pre_bytes",
        "mean_realized_frac_of_fp16",
        "mean_total_live_cache_bytes",
        "mean_prefill_s",
        "mean_compress_and_score_s",
        "mean_decode_s",
        "max_peak_allocated_bytes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for pol, s in part_c_res["policy_summaries"].items():
            row = {"policy": pol}
            row.update({k: s.get(k) for k in fieldnames[1:]})
            w.writerow(row)


def run_all(cfg: Task2Config, zip_path: Optional[Path] = None) -> None:
    set_all_seeds(cfg.seed)
    data_root = Path(cfg.data_root)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    revisions_obj = load_source_revisions(data_root)
    save_json(out_dir / "environment.json", collect_environment_info(cfg.device, revisions_obj))
    shutil.copy2(data_root / "data" / "local_source_revisions.json", out_dir / "local_source_revisions.json")

    timings: Dict[str, float] = {}

    if "A" in cfg.parts:
        print("\n================ TASK 2 PART A: ATTENTION OPERATORS ================", flush=True)
        t0 = time.perf_counter()
        res_a = run_part_a_benchmarks(device=cfg.device)
        timings["part_a_s"] = time.perf_counter() - t0
        save_json(out_dir / "part_a_attention.json", res_a)

    if "B" in cfg.parts:
        print("\n================ TASK 2 PART B: ASSOCIATIVE RECALL (MQAR) ================", flush=True)
        t0 = time.perf_counter()
        res_b = run_part_b(data_root=data_root, device=cfg.device)
        timings["part_b_s"] = time.perf_counter() - t0
        save_json(out_dir / "part_b_mqar.json", res_b)
        _write_part_b_summary_csv(out_dir / "part_b_summary.csv", res_b)

    if "C" in cfg.parts:
        print("\n================ TASK 2 PART C: PRETRAINED KV MEMORY ================", flush=True)
        t0 = time.perf_counter()
        res_c = run_part_c(
            data_root=data_root, revisions_obj=revisions_obj, device=cfg.device, limit=cfg.part_c_limit
        )
        timings["part_c_s"] = time.perf_counter() - t0
        save_json(out_dir / "part_c_kv_memory.json", res_c)
        _write_part_c_summary_csv(out_dir / "part_c_summary.csv", res_c)

    save_json(out_dir / "timings.json", timings)

    if zip_path is not None:
        zip_path = Path(zip_path)
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(out_dir):
                for fn in sorted(files):
                    full = Path(root) / fn
                    zf.write(full, arcname=str(Path("task2") / full.relative_to(out_dir)))
        print(f"\nSaved Task 2 archive to {zip_path} ({zip_path.stat().st_size:,} bytes)", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run ATML PA4 Task 2 end-to-end.")
    p.add_argument("--data-root", type=str, required=True)
    p.add_argument("--output-dir", type=str, default="results/task2")
    p.add_argument("--zip-path", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--parts", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    p.add_argument("--part-c-limit", type=int, default=None, help="Optional prompt limit for smoke tests")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Task2Config(
        data_root=args.data_root,
        output_dir=args.output_dir,
        device=args.device,
        parts=tuple(args.parts),
        part_c_limit=args.part_c_limit,
    )
    run_all(cfg, zip_path=Path(args.zip_path) if args.zip_path else None)


if __name__ == "__main__":
    main()
