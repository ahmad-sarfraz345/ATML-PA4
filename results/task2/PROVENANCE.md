# Task 2 final results provenance

- Parts A and B: Kaggle run 2 (commit 8be5875; B3 forget-gate bias 10.0). All non-B3 Part B runs are
  identical to run 1 (deterministic), so A/B were not re-run.
- Part C: Kaggle Part-C-only run (commit e14c15b; unclamped integer zero-point KV quantizer).
- Both runs used identical locked source revisions and torch/transformers/huggingface_hub versions.
- timings.json: part_a_s/part_b_s from run 2, part_c_s from the Part C run.
- Superseded runs kept for the report: results/task2_run1_kivibug_b3bias5 (clamped zero-point; B3 bias 5.0)
  and results/task2_run2_minoffset_b3bias10 (min-anchored offset).
