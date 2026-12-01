# Two-tier decode experiment — protocol and predictions (fixed BEFORE measurement)

Status: **protocol committed before any policy latency was measured.** The git
commit that adds this file is the timestamp. Predictions, grid, metrics and
success criteria below are not changed after seeing data; any deviation is
logged in the "Deviations" section at the end.

## Scope — what this is and is not

This is an **exploratory single-machine experiment** on a real language model
with a real slow tier. It is **not** the preregistered confirmatory campaign
(`preregistration.md`), which needs accelerators, production serving stacks
(vLLM, DeepSpeed-Inference, FlexGen), two or more machines and a held-out grid.
It cannot substitute for P0 in `path_to_accept.md`. What it adds: the first
measurement in this repository on an actual transformer's decode loop (not a
synthetic matrix chain), and a test of the model's quantitative predictions
that is independent of the regime labels.

## Setup

- Model: GPT-2 medium (`openai-community/gpt2-medium`, released weights, fp32,
  24 blocks, d = 1024, 355 M parameters). The harness reproduces the Hugging
  Face logits (max abs difference 3.8e-5 on a 12-token prompt).
- Fast tier: RAM. Slow tier: a virtual disk (`ext4` on `/dev/vda`, KVM guest),
  read with `O_DIRECT` (guest page cache bypassed; host-side caching cannot be
  excluded). Measured sequential read bandwidth ~3 GB/s vs ~5.5 GB/s RAM copy,
  so the tier gap is small (about 2-3x); this limits what can be concluded.
- Machine: 4 vCPU, 15 GiB RAM, a shared cloud sandbox. Noisy; see "Confounds".
- Decode: one token per step for a batch of sequences, KV cache length 32 + 4.
  The prompt is one 32-token sequence replicated over the batch (decode cost does
  not depend on cache values).
- Operating point: batch size moves `T_comp` (compute grows with the batch; the
  streamed bytes do not); the number of pinned blocks moves `R_C` and `D`.
- Definitions follow the reporting contract (Table 3): `W` = all weights + KV;
  `C_fast` = embeddings + pinned blocks + KV; `R_C = C_fast / W`;
  `T_comp` = step time with every block resident; `T_transfer` = isolated read of
  exactly the streamed blocks; `R_B = T_comp / T_transfer`. `T_comp` and
  `T_transfer` are re-measured inside every run, immediately before the policy
  timings of that run, because the disk drifts over minutes.

## Grid (chosen from isolated T_comp / T_transfer probes only, never from policy latencies)

- Batch sizes {1, 16, 64, 128}; pinned blocks {0, 6, 12, 18}
  (R_C ≈ 0.15, 0.36, 0.57, 0.78, straddling θ_C = 0.5; R_B spans ≈ 0.1 to ≈ 3).
- 5 independent runs per cell; 4 timed decode steps per timing after 1 discarded
  warm-up; cell order shuffled per run with a fixed seed (20261201).
- Policies at each operating point: `sync` (read a block, then compute it) and
  `overlap` (double-buffered: a background thread reads the next streamed block
  while the current block is computed), plus the `resident` reference.
- Not tested: KV-cache offload, quantisation, more than two buffers.

## Predictions (parameter-free; computed from the isolated measurements of the same run)

- `T_sync_pred    = T_comp + T_transfer`
- `T_overlap_pred = max(T_comp, T_transfer)`   (the paper's lower bound, ideal overlap)
- `S_pred = T_sync / T_overlap = 1 + min(R_B, 1/R_B)` — a speed-up from overlap
  that **peaks at R_B = 1** (maximum 2) and falls on both sides. This is a test
  of θ_B = 1 that does not use the regime label: it uses an outcome (the speed-up).

## Hypotheses, metrics and success criteria

- **E1 — residency direction (H1).** For each (batch, policy) series, mean
  `T_total` falls strictly as pinned blocks increase. Success: strictly
  monotone in at least 7 of the 8 series.
- **E2 — exposed-transfer floor (H2).** `T_total >= 0.95 * max(T_comp, T_transfer)`
  (5% tolerance for timing noise) in at least 95% of the (policy, cell, run)
  records.
- **E3 — a-priori latency prediction.** Median absolute relative error (MARE) of
  the prediction above, per policy, over all records, with a 95% bootstrap CI
  (10,000 resamples of records, seed 20261201). Success: framework MARE <= 20%
  for both policies **and** the framework beats both baselines for `overlap`
  with non-overlapping CIs. Baselines: B0 = `T_comp` only (ignores residency);
  B1 = `T_comp + T_transfer` for both policies (ignores overlap).
- **E4 — speed-up curve.** Per cell, measured `S = mean(T_sync) / mean(T_overlap)`.
  Success: Pearson r between `S` and `S_pred` across the 16 cells >= 0.8 **and**
  the mean measured `S` of cells with R_B in [0.5, 2] exceeds the mean measured
  `S` of cells with R_B < 0.25 and of cells with R_B > 2 (when such cells exist).
- **E5 — ranking inversion (reported, no success criterion).** The number of
  cells where `overlap` is measurably slower than `sync` (bootstrap CI of the
  per-cell ratio entirely below 1). The framework predicts none; a nonzero count
  would be a falsification of ideal overlap on this machine.

## Reporting rules

All 16 cells and every criterion are reported, including failures. Results are
labelled exploratory, single machine, one model, small tier gap. Nothing here is
tuned on the outcome; the only post-hoc analysis permitted is labelled as such.

## Known confounds (stated in advance)

- Shared VM: disk bandwidth and CPU availability drift between minutes.
- Compute and the read both use memory bandwidth, so ideal overlap can be missed
  for reasons unrelated to the framework.
- The slow tier is only 2-3x slower than RAM; in cells where `T_transfer` is
  within noise of `T_comp`, E4 is weakly informative.
- Possible host-side caching behind the virtual disk.
- The run was executed by an AI assistant in a cloud sandbox (disclosed in the
  manuscript Methods).

## Deviations

Two additions after the main results were seen, both labelled post hoc and outside E1–E5: (1) a contention measurement (`disk_tier_contention.py`) and (2) a check of the interpreter switch interval (`disk_tier_gil_check.py`), run to examine why ideal overlap was not reached; (3) a second, unchanged session (`records_run2.jsonl`) run after the first showed non-reproducible overlap behaviour. E2 narrowly missed its 95% criterion in session two (91.2%). No criterion, prediction or grid was altered.
