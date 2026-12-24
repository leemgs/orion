# Round-7 measurements and analysis: a clock-aware energy law, the reachable
# KV-cache boundary on one 16 GB board, and a third model family
# (out-of-sample test of the design law) — preregistered protocol

- **Registered**: 2026-12-24 (Asia/Seoul), committed to the repository **before**
  any Round-7 measurement was collected. The commit history (this protocol
  commit before the measurement commit) is the registration record, as for
  Rounds 3–6 (`gpu_energy_r3_protocol.md` … `gpu_energy_r6_protocol.md`).
- **Context**: Round 6 closed the Nature Electronics review at 4.5 on every
  rubric item, with the honest limits recorded in `NE-review-round6-orion.md`.
  Three of those limits are the Round-7 targets: (i) the design-law energy
  error tail (LOMO median 5.8%, p90 46.4%, max 131%; LORO p90 44.4%, max
  131.4%) is attributed to the SM clock state (300–1600 MHz) but the law has
  no clock term; (ii) the batched KV-cache grid stopped at a CUDA OOM at
  `(B,S)=(16,2048)`, so the largest feasible `(B,S)` and whether `R_B >= 1`
  can be reached inside one 16 GB board are not measured; (iii) the
  cross-architecture law rests on two model families (OPT, Qwen2.5) and one
  model family (Qwen2.5) was only ever seen *inside* the fit; (iv) the TPU
  slot was held by a queued kernel and no second accelerator could be
  measured.
- **Ethics**: every value written is measured on the device or computed from
  committed measured records; no fabricated or modelled value, no invented DOI,
  no device/circuit/silicon fabrication claim. Failed blocks, OOM errors,
  permission walls and negative results are recorded verbatim. `machine_shape`
  stays `NvidiaTeslaT4`. No portal login or submission is performed. The
  temporary Kaggle API token `pickle-orion-ne-r7-20261224` is captured into
  vault `KAGGLE_API_TOKEN`, used only for the Round-7 kernels, expired in the
  Kaggle UI and deleted from the vault at the end; `pickle-vigil-2nd-family-20261221`
  (if present), `KAGGLE_AUTH_CODE` and every other vault item are never touched.
- **Hardware**: the same Kaggle Tesla T4 ×2 runtime as Rounds 3–6 (two Tesla
  T4 boards, 14.56 GiB visible per board, 70 W board limit, CC 7.5) and its
  x86 host CPU. Driver, clocks, power-limit read-back, host CPU/RAM and RAPL
  presence are recorded in `run_info_r7_t4.json`.

## W1 — Clock-aware reformulation of the design law (analysis on committed records only; no new GPU)

Analysis script `code/experiments/analyze_gpu_energy_r7.py` reads the committed
raw window records of Rounds 4–6 (`code/results/gpu_energy_r4/…`,
`gpu_energy_r5/…`, `gpu_energy_r6/records_r6b_t4.jsonl`) and, when present,
the Round-7 records. The Round-6 operating-point table is reused unchanged:
the same 90 points (R4 records except the uncached `large_decode`; R5 prefill
records; the corrected-cache session `r6b_t4`; the R6 Z1 exclusion rule for
uncached decode blocks stays in force).

**What Round 6 did not use.** The Round-6 point table stored `sm_clock_mhz`,
which the probe reads *after* the timed window (a post-window snapshot), not
the in-window time series. Round 7 uses the committed per-window series that
were recorded but not yet analysed:

- `clock_samples_mhz` → window-mean, median, min, max and s.d. SM clock;
- `power_samples_w` → window-mean and max board power;
- `temp_samples_c` → window-mean and max temperature;
- `throttle_samples` → fraction of samples with a non-zero throttle-reason
  register (SW power cap = bit 0x4).

**Clock state.** θ = (window-mean SM clock) / f_ref, with f_ref = 1590 MHz
(the observed maximum in-window clock on this board).

### W1 — the clock-aware law (closed form)

1. **Arithmetic throughput** is tested *clock-invariant* and *clock-scaled*:
   - W1-A (R6 form): `T_arith = 2·N_dec·n_tok / A_dtype` (constant A_dtype);
   - W1-B (clock-scaled): `T_arith = 2·N_dec·n_tok / (A_dtype · θ^α)`, α fitted
     in-fold (grid {0, 0.5, 1, 1.5, 2}; α = 1 is the linear-clock hypothesis).
2. **Stream time**: R6 `T_stream = (W_dec+KV)/(ψ·B_fast)`; clock-scaled
   variant `(W_dec+KV)/(ψ·B_fast·θ^β)`, β fitted in-fold (grid above).
3. **Compute time** `T_comp = max(T_arith, T_stream)` (R6 rule).
4. **Clock-aware dynamic energy** (the new law):
   `E_step = P_idle·T_step + e_flop(dtype)·2·N_dec·n_tok + e_mem·(W_dec+KV+D)·θ²`
   The exponent γ = 2 is **fixed before fitting** from DVFS theory: dynamic
   energy per switching event is C·V² and the voltage scales approximately
   linearly with clock in the DVFS range, so energy per byte falls as θ².
   Sensitivity: γ is also fitted in-fold by grid search over
   {0, 0.5, 1, 1.5, 2, 2.5} and reported next to the fixed γ = 2 value; the
   R6 γ = 0 model is the reference.
   Coefficients e_flop(fp16), e_flop(fp32) and e_mem are fitted by least
   squares on the training folds only (same estimator as R6).
5. **Temperature**: no temperature term is added unless the residual shows a
   significant correlation; the Spearman correlation of the R6-model
   residual with window-mean temperature is reported as measured.

**Validation (fixed before running).**

- The R6 LOMO (leave-one-model-out: six checkpoint groups) and LORO
  (leave-one-regime-out) folds, point set and error definition are reused
  exactly. For every model (R6 reference, W1 clock-aware γ=2, W1 γ fitted,
  W1-B clock-scaled arithmetic, clock-scaled stream) report in-sample, LOMO
  and LORO median, p90 and maximum absolute relative error of `E_step`,
  `T_comp`, the sync-step prediction and `R_B`.
- **Measured-power check (not a fit input)**: compare the predicted dynamic
  energy `E_step − P_idle·T_step` with the measured
  `(P_window − P_idle)·T_step`; report the relative error and the Pearson
  correlation. This is a validation against the power series, not a model
  term (a model that used the measured power directly would be circular and
  is not reported as a law).

**Hypotheses (fixed before running).**

- **W1-H1 (power-capped throughput)**: scaling the arithmetic term by the
  measured clock worsens the LOMO median of `T_comp` (constant A_dtype is
  better) — the board is power-capped (throttle register non-zero) and the
  sustained throughput is set by the 70 W limit, so the SM clock is an
  outcome of DVFS, not a lever for throughput.
- **W1-H2 (clock-aware energy)**: the γ = 2 clock-aware dynamic energy
  reduces the LOMO p90 (R6: 46.4%) and maximum (R6: 131.0%) absolute relative
  energy error, and the LORO p90/max (R6: 44.4% / 131.4%). Target: LOMO
  p90 ≤ 30% and max ≤ 70%.
- **W1-H3 (fitted exponent)**: the in-fold fitted γ is positive and closest to
  2; report the fitted grid value per fold.
- **W1-H4 (temperature)**: no significant residual–temperature correlation is
  expected (|Spearman ρ| < 0.4); report otherwise.
- **W1-H5 (window series vs snapshot)**: report the Spearman correlation
  between the post-window `sm_clock_mhz` snapshot and the in-window clock
  mean, to quantify the Round-6 covariate error.

## W2 — Batched KV-cache decode: the reachable maximum and OOM boundary (OPT-1.3B fp16, one T4)

- **Model and probe**: `facebook/opt-1.3b` fp16, the Round-6 corrected probe
  path (cached decode with `past_key_values`, cache-growth verification,
  `position_ids` clamped to `max_position_embeddings − 1`, restore check,
  logits against the resident reference, tolerance 1e-3). Same `f=0.5`,
  `D = clamp(ceil(2.0 s/t_token), 16, 128)`, 2 warm-up windows, 10 measured
  windows.
- **Grid (B, S), in this order** — the first feasible block above the
  Round-6 maximum `(8,2048)/(16,1024)` (B·S = 16,384) and the Round-6 OOM
  point `(16,2048)`:
  `(16,1536)`, `(12,2048)`, `(16,1792)`, `(14,2048)`, `(16,1920)`.
- **Policies**: `resident` and `sync_pinned` (f = 0.5). A point that raises
  CUDA OOM is caught, emptied, recorded verbatim (message, requested bytes)
  and the grid continues; no silent substitution.
- **Predictions**:
  - **W2-H1**: the largest feasible `B·S` is identified and recorded with its
    peak allocated memory; the OOM boundary is reported as
    `feasible <= B·S < first-OOM`.
  - **W2-H2**: report the measured `R_B = T_comp/T_transfer` at the feasible
    maximum and whether the overlap boundary `R_B >= 1` is reached inside the
    16 GB board (a negative result is recorded as measured).
  - **W2-H3**: every successful point keeps logits exact (`logit_max_abs_diff`
    ≤ 1e-3) and the restore self-check ≤ 1e-5.
  - **W2-H4**: step time follows `(W_dec + KV)` bytes per step (KV share and
    measured bytes/s reported).

## W3 — Third model family (out-of-sample test of the design law)

- **Model chain** (first that loads on one board is used; every load error is
  recorded): `mistralai/Mistral-7B-v0.3` (Apache-2.0; 32 layers, GQA with 8 KV
  heads, RoPE, RMSNorm, SwiGLU) → `HuggingFaceTB/SmolLM2-1.7B` (Apache-2.0,
  Llama-style GQA) → `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (Apache-2.0).
- **Points** (identical to the Round-6 Z3a second-family layout): fp16
  `resident` prefill (T=512) and decode, `sync_pinned` f=0.5 prefill and
  decode, `overlap_pinned` f=0.5 prefill and decode; 3 warm-ups, 10 windows;
  logits against the fp16 resident reference (tolerance 1e-3); if the model
  is larger than one board it is recorded as `placement: two_board` and the
  single-board layout is not claimed.
- **Out-of-sample prediction (fixed rule)**: the design-law constants are
  fitted on the **OPT and Qwen2.5 points only** (Rounds 4–6 table, R7 records
  excluded) and then applied *without refitting* to the third-family points.
  Report median and maximum absolute relative error of `T_comp`, `E_step`
  (R6 and clock-aware) and `R_B`; report the achieved efficiency
  `κ = 2·N_dec·T/(T_comp·F_peak)` (prefill), the measured FP16 prefill
  throughput, the KV bytes per token, the predicted
  `(B·S)* = W_dec/kv_bytes_per_token`, and the transfer-time prediction error
  `T_transfer` vs `D/B_slow`.
- **Hypotheses**:
  - **W3-H1**: third-family prefills fall inside the OPT/Qwen range of
    achieved fp16 throughput (median |error| of the out-of-sample `T_comp`
    prediction ≤ 35%).
  - **W3-H2**: transfer time agrees with `D/B_slow` within ±15%.
  - **W3-H3**: `(B·S)*` of the third family is reported and the GQA effect on
    `(B·S)*` is quantified against OPT's 12,294 tokens.
  - **W3-H4**: residency direction holds (offloaded step > resident step) with
    logits exact.

## W4 — TPU / second-architecture capability re-check (one look, no waiting)

- Query the status of the Round-5 and Round-6 TPU capability kernels
  (`geunsiklim/orion-r5-tpu-cap`, `geunsiklim/orion-r6-tpu-cap`) once.
- If either has finished or been cancelled (slot free), push one capability
  kernel `geunsiklim/orion-r7-tpu-cap` (`enable_tpu: true`, `machine_shape:
  TpuV5E8`, environment check only, no scientific data) and check its status
  at most twice while the T4 session runs and once at the end. If it stays
  `QUEUED`, the status text is recorded verbatim, the kernel is cancelled if a
  cancel control is available in the UI, and no further waiting is done.
- If a second-architecture accelerator (TPU / P100 / A100) is allocated and
  runnable, only then is a minimal capability + streaming-bandwidth block
  measured; nothing is promised in advance.

## Session and statistics

- One fresh kernel run (`r7_t4`), script `code/experiments/gpu_energy_r7_probe.py`;
  its SHA-256, device, driver, checkpoint revisions and grids are recorded in
  `run_info_r7_t4.json`. A smoke kernel (`--smoke`, never used as data)
  checks the code path first.
- Per-window raw JSONL for every block; 95% percentile bootstrap confidence
  interval (10,000 resamples, seed 20261224) over windows per point; mean ±
  sample s.d. with n and session tag; warm-up steps discarded.
- Negative or null outcomes are recorded as measured.

## Analysis outputs

`code/experiments/analyze_gpu_energy_r7.py` reads the committed raw records
only and writes `code/results/gpu_energy_r7/summary.json`, the macros
`paper/generated_gpu_energy_r7.tex`, the SI tables
`paper/generated_gpu_energy_r7_*.tex`, and the clock-aware figure
`paper/figures/orion_clock_law.png` (measured records only).

## Post-failure amendment (2026-12-24, written after the failed first attempt and before the re-run)

**Second attempt (`geunsiklim/orion-r7-z2b`, 2026-12-24 09:47--09:51 UTC) and
second amendment.** With the block run in a fresh process, all ten boundary
candidates still raised CUDA out of memory, with identical accounting at every
point (`11.97 GiB allocated by PyTorch, 2.38 GiB reserved but unallocated`,
64.81 MiB free). The accounting identifies the cause: at a full-length prefill
the eager-attention score buffer (batch x heads x S x S, twice with the
softmax output) adds several gibibytes on top of the decoder weights and the
KV cache, so the prefill, not the decode state, sets the memory ceiling
(for example at `(16,1536)`: 2.42 GiB weights + 4.83 GiB KV + about 4.8 GiB
attention buffers > 14.56 GiB). Since no record was produced, no measurement
value exists from this attempt (`run_info_r7_z2b_attempt2.json` is archived).
Amendment: in the Z2B block the KV cache is built by feeding the prompt in
chunks of 128 tokens (causal attention over the growing cache is unchanged;
the prefill is a cache-construction step and **not** a measured quantity in Z2:
measured quantities are the isolated resident decode step, the isolated host
transfer, the timed decode windows and the logit check). The equivalence of
chunked and full prefill is checked at the start of the block on a
`(2, min(512, 4*chunk))` prompt (last-position logits, tolerance 1e-3) and the
difference is recorded in the run info (`chunked_prefill_check`). Everything
else in the Z2B block (grid order, policies, windows, restore check, cache
growth check, logit check, OOM recording) is unchanged.

**Third attempt (`geunsiklim/orion-r7-z2b`, 2026-12-24 09:58--09:59 UTC) and
third amendment.** With 128-token chunked prefill the chunked/full-prefill
check recorded `max|dlogit| = 3.1e-2` on `(2,512)` (cache length exact 512) and
all ten candidates still raised CUDA out of memory, quickly. The accounting
shows the cause: the reference-decode scheme holds the decoded cache snapshot
and the growing decode cache at the same time, so the live working set is
about `2 x (weights + KV)`; at `(16,1536)` PyTorch had 12.10 GiB allocated and
2.22 GiB *reserved but unallocated* (fragmentation) and was 104 MiB short; at
`(12,2048)` 36 MiB short. Third amendment: re-run the same Z2B grid with the
allocator option `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (removes
the 1--2 GiB fragmentation reserve); the probe code, grid, policies, windows
and checks are unchanged. The chunked/full-prefill difference is recorded as
measured (not claimed to be within 1e-3); the in-block reference logits used
for the logit check come from the same cache, so the per-point logit and
restore checks are unaffected.

**What happened.** The first Round-7 kernel run (`geunsiklim/orion-r7-t4`,
2026-12-24 09:37:31--09:42 UTC) wrote **0 records**. Its log shows: (i) the
primary third-family model `mistralai/Mistral-7B-v0.3` (7.25 B parameters,
14.5 GB fp16) loaded on one board and completed the resident prefill
(10 windows, pilot 467.7 ms) and resident decode (10 windows, D=27 tokens,
pilot 74.7 ms/token) points, then the host-pinned offload setup raised CUDA
out of memory (`Tried to allocate 20.00 MiB; ... this process has 14.53 GiB
memory in use`); the exception propagated out of the block, so the 20 resident
window records already measured were discarded; (ii) the following Z2B block
then raised CUDA out of memory at **every** one of the five registered
candidates with `of the allocated memory 11.97--12.62 GiB is allocated by
PyTorch, and 2.39--1.73 GiB is reserved by PyTorch but unallocated`, i.e. the
candidates were not measured on a clean board. The failed run's
`run_info_r7_t4.json` is archived as
`code/results/gpu_energy_r7/run_info_r7_t4_attempt1.json`. Because no record
was produced, no measurement value exists from this attempt.

**Amendments (before the re-run; grids otherwise unchanged).**

1. **Separate kernel per block.** The Z2B boundary grid and the Z3D third-family
   block are run in two separate kernels (`geunsiklim/orion-r7-z2b` and
   `geunsiklim/orion-r7-z3d`), so each block starts from a clean process and
   the first block's allocator state cannot affect the second. Session tags
   `r7_z2b` and `r7_z3d`; both record the same protocol.
2. **Third-family block.** An offload-setup CUDA OOM is caught inside the
   block: the error text is recorded (`offload_error`) and the resident
   records already measured are kept. The primary model (`Mistral-7B-v0.3`)
   stays in the chain; if its host-pinned offload cannot be allocated on the
   board it contributes its measured **resident** prefill and decode points as
   a larger-checkpoint anchor, and the next model in the chain
   (`HuggingFaceTB/SmolLM2-1.7B`, fallback `TinyLlama/TinyLlama-1.1B-Chat-v1.0`)
   carries the complete six-point layout (resident prefill/decode,
   `sync_pinned` f=0.5 prefill/decode, `overlap_pinned` f=0.5 prefill/decode).
   Both are reported; the out-of-sample rule (constants fitted on OPT and
   Qwen2.5.1 points only) is unchanged and applied to each new family.
3. **Batch-extended boundary candidates.** If the five registered candidates
   (B<=16) stay infeasible, the same `B*S` (24,576 and 32,768 tokens) is probed
   at larger batch and smaller context, which lowers the transient
   attention-score working set: `(24,1024)`, `(32,768)`, `(48,512)` at 24,576
   tokens and `(32,1024)`, `(64,512)` at 32,768 tokens. These five candidates
   are appended to the Z2B grid in that order; the same policies, windows,
   cache verification, logit check and OOM-recording rule apply. The purpose
   is unchanged: find the largest feasible `B*S` on the 16 GB board and test
   whether the overlap boundary `R_B = 1` is reachable inside it.
4. The smoke kernel is re-run before the two measurement kernels; it is never
   used as data.

Everything else in this protocol (W1 clock-aware analysis, hypotheses,
statistics, ethics, token handling) is unchanged.

## What this does not establish

- No device, circuit, silicon or interposer was fabricated; no HBM2 device was
  measured; host CPU energy is not reported (no RAPL domain).
- One T4×2 PCIe topology; one host CPU.
- The clock-aware energy law uses the measured in-window SM clock; it does not
  model why DVFS chose a clock (the power cap is reported, not controlled).
- OPT positional embeddings cap `S ≤ 2048`; the batched grid uses one model
  (OPT-1.3B fp16) and one offload fraction (`f=0.5`).
- The third family is fp16 only; the 70 B corrected projection remains a
  projection.
- No production serving stack, no request queueing, no multi-node fabric.
