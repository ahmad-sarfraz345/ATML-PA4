"""End-to-end orchestrator for ATML PA4 Task 3: Policy Distillation and Speculative Decoding.

Every stage writes its outputs under --output-dir (zipped at the end) and is skipped when its output
already exists, so an interrupted run can be resumed. Merged FP16 checkpoints go to --work-dir and are
NOT zipped (they are reproducible from the base model + saved adapter).

With --gpus 2, independent untimed stages run in parallel subprocesses pinned to one GPU each via
CUDA_VISIBLE_DEVICES; every latency/throughput measurement runs alone on the first GPU.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from .config import (
    DRAFT_MODEL_ID,
    DRAFT_NAMES,
    EOS_IGNORE_NUM_MATH_PROMPTS,
    EVAL_REPS,
    GAMMAS,
    METHODS,
    SEED,
    SPEED_MAX_NEW_TOKENS,
    TARGET_MODEL_ID,
    TRAIN_SEEDS,
    UNMERGED_TIMING_RUN,
    run_name,
)

RUN_NAMES = [run_name(m, s) for m in METHODS for s in TRAIN_SEEDS]
STAGES = ("sanity", "pool", "banks_course", "train", "student_banks", "quality", "bank_metrics", "speed", "analysis")


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------

def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Ctx:
    """Shared per-process context: paths, revisions, tokenizer, prompts, EOS ids."""

    def __init__(self, data_root: str, output_dir: str, work_dir: str, force: bool = False):
        from transformers import GenerationConfig

        from .data import eos_ids_from, load_test_prompts, load_training_prompts
        from .models import load_revisions, load_tokenizer

        self.data_root = Path(data_root)
        self.out = Path(output_dir)
        self.work = Path(work_dir)
        self.force = force
        self.out.mkdir(parents=True, exist_ok=True)
        self.work.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            # Create the CUDA context up front: memory-stat calls such as reset_peak_memory_stats
            # raise "Invalid device argument" in a fresh process before any CUDA allocation.
            torch.cuda.set_device(self.device)
            torch.empty(1, device=self.device)
            torch.cuda.synchronize(self.device)
        self.revisions = load_revisions(self.data_root)
        self.tok = load_tokenizer(self.revisions, "target")
        self.test_prompts = load_test_prompts(self.data_root)
        self.train_prompts = load_training_prompts(self.data_root)
        rev_t = self.revisions["revisions"].get("model_target")
        rev_d = self.revisions["revisions"].get("model_draft")
        gc_t = GenerationConfig.from_pretrained(TARGET_MODEL_ID, **({"revision": rev_t} if rev_t else {}))
        gc_d = GenerationConfig.from_pretrained(DRAFT_MODEL_ID, **({"revision": rev_d} if rev_d else {}))
        self.eos_ids = eos_ids_from(gc_t)
        if sorted(self.eos_ids) != sorted(eos_ids_from(gc_d)):
            raise RuntimeError("Target and draft EOS ids differ")

    def done(self, path: Path) -> bool:
        return path.exists() and not self.force

    def merged_dir(self, run: str) -> Path:
        return self.work / "merged" / run

    def load_draft_model(self, name: str):
        from .models import load_draft, load_merged

        if name == "original":
            return load_draft(self.revisions, self.device)
        md = self.merged_dir(name)
        if not (md / "config.json").exists():
            self.ensure_merged(name)
        return load_merged(md, self.device)

    def ensure_merged(self, run: str) -> Dict[str, Any]:
        """Merge the run's saved adapter into a fresh FP16 backbone (re-creates it after a restart)."""
        from .data import chat_prompt_ids
        from .distill import merge_adapter
        from .models import load_draft

        merge_json = self.out / "runs" / run / "merge.json"
        md = self.merged_dir(run)
        if (md / "config.json").exists() and merge_json.exists():
            return load_json(merge_json)
        verify = [chat_prompt_ids(self.tok, p["prompt"]) for p in
                  self.train_prompts["math"][:4] + self.train_prompts["short"][:4]]
        res = merge_adapter(lambda: load_draft(self.revisions, self.device),
                            self.out / "runs" / run / "adapter", md, verify, self.device)
        res["verify_prompts"] = "first 4 GSM8K + first 4 short-form training prompts"
        save_json(merge_json, res)
        free_cuda()
        return res


# ----------------------------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------------------------

def stage_sanity(ctx: Ctx) -> None:
    from .data import chat_prompt_ids
    from .evaluate import check_real_sampler, check_split_prefill, check_tokenizers, run_toy_checks
    from .models import load_draft, load_target, load_tokenizer

    path = ctx.out / "sanity.json"
    write_environment(ctx.out, str(ctx.data_root))
    if ctx.done(path):
        print("[sanity] exists, skipping", flush=True)
        return
    res: Dict[str, Any] = {}
    tok_d = load_tokenizer(ctx.revisions, "draft")
    texts = [p["prompt"] for p in ctx.test_prompts] + [p["prompt"] for c in ("math", "short") for p in ctx.train_prompts[c]]
    res["tokenizers"] = check_tokenizers(ctx.tok, tok_d, texts)
    if not res["tokenizers"]["all_identical"]:
        raise RuntimeError("Target/draft tokenizers or chat templates disagree")
    res["eos_ids"] = ctx.eos_ids

    t0 = time.perf_counter()
    target = load_target(ctx.revisions, ctx.device)
    t1 = time.perf_counter()
    draft = load_draft(ctx.revisions, ctx.device)
    t2 = time.perf_counter()
    res["model_load_s"] = {"target": t1 - t0, "draft": t2 - t1}
    res["vocab_size"] = {"target": target.config.vocab_size, "draft": draft.config.vocab_size}
    if target.config.vocab_size != draft.config.vocab_size:
        raise RuntimeError("Target and draft logits have different vocabulary sizes")

    probe = [chat_prompt_ids(ctx.tok, p["prompt"]) for p in ctx.test_prompts[:2] + ctx.test_prompts[60:62]]
    res["split_prefill_target"] = check_split_prefill(target, probe, ctx.device)
    res["split_prefill_draft"] = check_split_prefill(draft, probe, ctx.device)
    res["real_sampler_checks"] = check_real_sampler(target, draft, probe[0], ctx.eos_ids, ctx.device)
    print(f"[sanity] real-model sampler checks pass={res['real_sampler_checks']['all_pass']}", flush=True)
    del target, draft
    free_cuda()

    t3 = time.perf_counter()
    res["toy_markov_chi_square"] = run_toy_checks(100_000)
    res["toy_markov_chi_square"]["wall_s"] = time.perf_counter() - t3
    print(f"[sanity] toy chi-square pass={res['toy_markov_chi_square']['pass']} "
          f"(exact p={res['toy_markov_chi_square']['exact_sampler']['p_value']:.4f}, "
          f"buggy p={res['toy_markov_chi_square']['negative_control_residual_replaced_by_p']['p_value']:.2e})",
          flush=True)
    save_json(path, res)


def stage_pool(ctx: Ctx) -> None:
    from .distill import build_teacher_pool
    from .models import load_target

    path = ctx.out / "teacher_pool.json"
    if ctx.done(path):
        print("[pool] exists, skipping", flush=True)
        return
    if ctx.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(ctx.device)
    teacher = load_target(ctx.revisions, ctx.device)
    pool = build_teacher_pool(teacher, ctx.tok, ctx.train_prompts, ctx.eos_ids, ctx.device)
    save_json(path, pool)
    print(f"[pool] {pool['n_responses']} responses, {pool['n_tokens_generated']} tokens, "
          f"{pool['teacher_generation_s']:.1f}s", flush=True)
    del teacher
    free_cuda()


def _save_bank(ctx: Ctx, res: Dict[str, Any]) -> None:
    from .evaluate import write_jsonl_gz

    write_jsonl_gz(ctx.out / "banks" / f"{res['bank']}.jsonl.gz", res["records"])
    save_json(ctx.out / "banks" / f"{res['bank']}_meta.json",
              {k: v for k, v in res.items() if k != "records"} | {"n_records": len(res["records"])})


def stage_banks_course(ctx: Ctx) -> None:
    from .evaluate import bank_sampler_speculative, bank_sampler_target_only, generate_bank
    from .models import load_draft, load_target

    banks = ctx.out / "banks"
    needed = [b for b in ("teacher", "original_draft", "exact_spec_original_gamma4")
              if not ctx.done(banks / f"{b}.jsonl.gz")]
    if not needed:
        print("[banks_course] exist, skipping", flush=True)
        return
    target = load_target(ctx.revisions, ctx.device)
    draft = load_draft(ctx.revisions, ctx.device)
    for b in needed:
        if b == "teacher":
            fn, ck = bank_sampler_target_only(target, ctx.eos_ids, ctx.device), TARGET_MODEL_ID
        elif b == "original_draft":
            fn, ck = bank_sampler_target_only(draft, ctx.eos_ids, ctx.device), DRAFT_MODEL_ID
        else:
            fn, ck = bank_sampler_speculative(target, draft, ctx.eos_ids, ctx.device), \
                f"exact speculative sampling: target={TARGET_MODEL_ID}, draft={DRAFT_MODEL_ID}, gamma=4"
        res = generate_bank(b, ctx.test_prompts, ctx.tok, fn, ck)
        _save_bank(ctx, res)
        print(f"[banks_course] {b}: {len(res['records'])} records in {res['generation_s']:.1f}s", flush=True)
    del target, draft
    free_cuda()


def stage_train(ctx: Ctx, runs: Sequence[str]) -> None:
    from .distill import train_student
    from .models import load_draft, load_target

    for run in runs:
        method, seed = run.rsplit("_s", 1)
        seed = int(seed)
        run_dir = ctx.out / "runs" / run
        if ctx.done(run_dir / "training_summary.json"):
            print(f"[train] {run} exists, skipping training", flush=True)
        else:
            set_all_seeds(seed)
            pool = load_json(ctx.out / "teacher_pool.json") if method == "off_policy" else None
            teacher = load_target(ctx.revisions, ctx.device)
            draft = load_draft(ctx.revisions, ctx.device)
            res = train_student(method, seed, teacher, draft, ctx.tok, ctx.train_prompts, ctx.eos_ids,
                                ctx.device, run_dir, teacher_pool=pool)
            print(f"[train] {run}: {res['n_updates']} updates, {res['n_skipped_updates']} skipped, "
                  f"{res['time_s']['total_training_loop']:.1f}s", flush=True)
            del teacher, draft, pool
            free_cuda()
        m = ctx.ensure_merged(run)
        print(f"[train] {run}: merged (max |dlogit| merged vs unmerged = "
              f"{m['merged_vs_unmerged_max_abs_logit_diff']:.3e})", flush=True)


def stage_student_banks(ctx: Ctx, runs: Sequence[str]) -> None:
    from .evaluate import bank_sampler_target_only, generate_bank

    for run in runs:
        bank = f"student_{run}"
        if ctx.done(ctx.out / "banks" / f"{bank}.jsonl.gz"):
            print(f"[student_banks] {bank} exists, skipping", flush=True)
            continue
        model = ctx.load_draft_model(run)
        res = generate_bank(bank, ctx.test_prompts, ctx.tok, bank_sampler_target_only(model, ctx.eos_ids, ctx.device),
                            f"merged {run} ({ctx.merged_dir(run)})")
        _save_bank(ctx, res)
        print(f"[student_banks] {bank}: {res['generation_s']:.1f}s", flush=True)
        del model
        free_cuda()


def stage_quality(ctx: Ctx, models: Sequence[str]) -> None:
    from .evaluate import evaluate_answer_quality, write_jsonl_gz
    from .models import load_target

    for name in models:
        path = ctx.out / "quality" / f"{name}.jsonl.gz"
        if ctx.done(path):
            print(f"[quality] {name} exists, skipping", flush=True)
            continue
        model = load_target(ctx.revisions, ctx.device) if name == "target" else ctx.load_draft_model(name)
        t0 = time.perf_counter()
        rows = evaluate_answer_quality(model, name, ctx.tok, ctx.test_prompts, ctx.eos_ids, ctx.device, EVAL_REPS)
        write_jsonl_gz(path, rows)
        save_json(ctx.out / "quality" / f"{name}_meta.json", {"model": name, "wall_s": time.perf_counter() - t0})
        del model
        free_cuda()


def stage_bank_metrics(ctx: Ctx) -> None:
    from .evaluate import compute_bank_metrics, read_jsonl_gz, write_jsonl_gz
    from .models import load_target

    path = ctx.out / "bank_metrics.jsonl.gz"
    if ctx.done(path):
        print("[bank_metrics] exists, skipping", flush=True)
        return
    bank_names = ["teacher", "original_draft", "exact_spec_original_gamma4"] + [f"student_{r}" for r in RUN_NAMES]
    records: List[Dict[str, Any]] = []
    for b in bank_names:
        records.extend(read_jsonl_gz(ctx.out / "banks" / f"{b}.jsonl.gz"))
    target = load_target(ctx.revisions, ctx.device)
    drafts = {n: ctx.load_draft_model(n) for n in DRAFT_NAMES}
    t0 = time.perf_counter()
    rows = compute_bank_metrics(target, drafts, ctx.tok, records, ctx.device)
    write_jsonl_gz(path, rows)
    save_json(ctx.out / "bank_metrics_meta.json", {"n_rows": len(rows), "wall_s": time.perf_counter() - t0,
                                                    "banks": bank_names, "drafts": list(DRAFT_NAMES)})
    del target, drafts
    free_cuda()


def stage_speed(ctx: Ctx) -> None:
    """All timing. Must run with no other GPU work on the machine."""
    from peft import PeftModel

    from .evaluate import run_speed_benchmark, run_step_costs, run_unmerged_timing
    from .models import load_draft, load_target

    sp = ctx.out / "speed"
    todo = {k: not ctx.done(sp / f"{k}.json") for k in ("step_costs", "main", "eos_ignore", "unmerged")}
    if not any(todo.values()):
        print("[speed] exists, skipping", flush=True)
        return
    t0 = time.perf_counter()
    target = load_target(ctx.revisions, ctx.device)
    load_s = {"target": time.perf_counter() - t0}
    drafts = {}
    for n in DRAFT_NAMES:
        t1 = time.perf_counter()
        drafts[n] = ctx.load_draft_model(n)
        load_s[n] = time.perf_counter() - t1
    save_json(sp / "model_load_s.json", load_s)

    if todo["step_costs"]:
        rows = run_step_costs(target, drafts, ctx.tok, ctx.test_prompts, ctx.device, GAMMAS)
        save_json(sp / "step_costs.json", rows)
        print("[speed] step costs done", flush=True)
    if todo["main"]:
        res = run_speed_benchmark(target, drafts, ctx.tok, ctx.test_prompts, ctx.eos_ids, ctx.device, GAMMAS,
                                  EVAL_REPS, SPEED_MAX_NEW_TOKENS, ignore_eos=False, label="main_eos_aware")
        save_json(sp / "main.json", res)
    if todo["eos_ignore"]:
        math24 = [p for p in ctx.test_prompts if p["domain"] == "math"][:EOS_IGNORE_NUM_MATH_PROMPTS]
        res = run_speed_benchmark(target, drafts, ctx.tok, math24, ctx.eos_ids, ctx.device, GAMMAS,
                                  EVAL_REPS, SPEED_MAX_NEW_TOKENS, ignore_eos=True, label="fixed64_ignore_eos")
        save_json(sp / "eos_ignore.json", res)
    if todo["unmerged"]:
        run = run_name(*UNMERGED_TIMING_RUN)
        base = load_draft(ctx.revisions, ctx.device)
        unmerged = PeftModel.from_pretrained(base, str(ctx.out / "runs" / run / "adapter")).eval()
        rows = run_unmerged_timing(target, drafts[run], unmerged, ctx.tok, ctx.test_prompts, ctx.eos_ids,
                                   ctx.device, GAMMAS, SPEED_MAX_NEW_TOKENS)
        save_json(sp / "unmerged.json", {"run": run, "rows": rows})
        del unmerged, base
    del target, drafts
    free_cuda()


def stage_analysis(ctx: Ctx) -> None:
    from .analysis import run_analysis

    run_analysis(ctx)


# ----------------------------------------------------------------------------------------------
# Multi-GPU scheduling
# ----------------------------------------------------------------------------------------------

def _pump(stream, tag: str, log_file: Path) -> None:
    with open(log_file, "a", encoding="utf-8") as lf:
        for line in iter(stream.readline, ""):
            sys.stdout.write(f"[{tag}] {line}")
            sys.stdout.flush()
            lf.write(line)
            lf.flush()


def _spawn(args: argparse.Namespace, gpu: int, stage_args: List[str], tag: str) -> subprocess.Popen:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cmd = [sys.executable, "-u", "-m", "src.task3.run_task3", "--data-root", args.data_root, "--output-dir",
           args.output_dir, "--work-dir", args.work_dir, "--gpus", "1"] + (["--force"] if args.force else []) + stage_args
    log_dir = Path(args.output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tag)
    threading.Thread(target=_pump, args=(proc.stdout, tag, log_dir / f"{safe}.log"), daemon=True).start()
    return proc


def _run_parallel(args: argparse.Namespace, jobs: Dict[int, List[List[str]]]) -> None:
    """jobs: gpu -> list of stage-arg lists run sequentially on that GPU; GPUs run concurrently."""
    def _worker(gpu: int, seq: List[List[str]], errors: List[str]) -> None:
        for stage_args in seq:
            tag = f"gpu{gpu}:{'-'.join(a for a in stage_args if not a.startswith('--'))}"
            p = _spawn(args, gpu, stage_args, tag)
            if p.wait() != 0:
                errors.append(f"{tag} exited with code {p.returncode}")
                return

    errors: List[str] = []
    threads = [threading.Thread(target=_worker, args=(g, s, errors)) for g, s in jobs.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError("; ".join(errors))


def run_all(args: argparse.Namespace) -> None:
    timings: Dict[str, float] = {}
    out = Path(args.output_dir)
    n_gpu = args.gpus

    def _phase(name: str, jobs: Dict[int, List[List[str]]]) -> None:
        print(f"\n================ TASK 3 PHASE: {name} ================", flush=True)
        t0 = time.perf_counter()
        if n_gpu >= 2:
            _run_parallel(args, jobs)
        else:
            _run_parallel(args, {0: [a for seq in jobs.values() for a in seq]})
        timings[name] = time.perf_counter() - t0
        save_json(out / "phase_timings.json", timings)

    off, on = METHODS
    s0, s1 = TRAIN_SEEDS
    _phase("1_sanity_pool_banks", {0: [["--stage", "sanity"], ["--stage", "pool"]],
                                   1: [["--stage", "banks_course"]]})
    _phase("2_distillation", {0: [["--stage", "train", "--runs", run_name(off, s0), run_name(on, s0)]],
                              1: [["--stage", "train", "--runs", run_name(off, s1), run_name(on, s1)]]})
    _phase("3_student_banks_quality", {
        0: [["--stage", "student_banks", "--runs", run_name(off, s0), run_name(on, s0)],
            ["--stage", "quality", "--models", "target", "original", run_name(off, s0)]],
        1: [["--stage", "student_banks", "--runs", run_name(off, s1), run_name(on, s1)],
            ["--stage", "quality", "--models", run_name(on, s0), run_name(off, s1), run_name(on, s1)]],
    })
    _phase("4_bank_metrics", {0: [["--stage", "bank_metrics"]]})
    _phase("5_speed_single_gpu", {0: [["--stage", "speed"]]})
    _phase("6_analysis", {0: [["--stage", "analysis"]]})


def write_environment(out: Path, data_root: str) -> None:
    from .models import load_revisions

    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            pr = torch.cuda.get_device_properties(i)
            gpus.append({"index": i, "name": pr.name, "total_memory_bytes": int(pr.total_memory)})
    import peft
    import transformers

    save_json(out / "environment.json", {
        "python_version": platform.python_version(), "platform": platform.platform(),
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__, "peft_version": peft.__version__,
        "gpus": gpus, "seed": SEED, "target_model": TARGET_MODEL_ID, "draft_model": DRAFT_MODEL_ID,
        "dtype": "float16", "attn_implementation": "sdpa", "source_revisions": load_revisions(Path(data_root)),
    })


def make_zip(out: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(out):
            for fn in sorted(files):
                full = Path(root) / fn
                zf.write(full, arcname=str(Path("task3") / full.relative_to(out)))
    print(f"\nSaved Task 3 archive to {zip_path} ({zip_path.stat().st_size:,} bytes)", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run ATML PA4 Task 3 end-to-end.")
    p.add_argument("--data-root", required=True)
    p.add_argument("--output-dir", default="results/task3")
    p.add_argument("--work-dir", default="task3_work", help="Merged checkpoints (not zipped)")
    p.add_argument("--zip-path", default=None)
    p.add_argument("--stage", default="all", choices=("all",) + STAGES)
    p.add_argument("--runs", nargs="*", default=None, help="Run names for train/student_banks")
    p.add_argument("--models", nargs="*", default=None, help="Model names for quality")
    p.add_argument("--gpus", type=int, default=None, help="GPUs to use (default: all visible, max 2)")
    p.add_argument("--force", action="store_true", help="Recompute stages whose outputs exist")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.gpus is None:
        args.gpus = min(2, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    set_all_seeds(SEED)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "all":
        # The parent never touches CUDA (that would hold a context on GPU 0 during timing);
        # environment.json is written by the sanity-stage subprocess.
        try:
            run_all(args)
        finally:
            # Zip whatever exists, even after a failure, so partial results can be downloaded.
            if args.zip_path:
                make_zip(out, Path(args.zip_path))
        return

    ctx = Ctx(args.data_root, args.output_dir, args.work_dir, force=args.force)
    if args.stage == "sanity":
        stage_sanity(ctx)
    elif args.stage == "pool":
        stage_pool(ctx)
    elif args.stage == "banks_course":
        stage_banks_course(ctx)
    elif args.stage == "train":
        stage_train(ctx, args.runs or RUN_NAMES)
    elif args.stage == "student_banks":
        stage_student_banks(ctx, args.runs or RUN_NAMES)
    elif args.stage == "quality":
        stage_quality(ctx, args.models or (["target"] + list(DRAFT_NAMES)))
    elif args.stage == "bank_metrics":
        stage_bank_metrics(ctx)
    elif args.stage == "speed":
        stage_speed(ctx)
    elif args.stage == "analysis":
        stage_analysis(ctx)
    if args.zip_path:
        make_zip(out, Path(args.zip_path))


if __name__ == "__main__":
    main()
