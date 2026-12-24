# Round-6 measurements: a unified cross-architecture design law, the batched
# KV-cache decode grid (weight-dominated to KV-dominated), a second model family
# (Qwen2.5), and a second-session reproducibility repeat — preregistered protocol

- **Registered**: 2026-12-24 (Asia/Seoul), committed to the repository **before**
  any Round-6 measurement was collected. The commit history (this protocol
  commit before the measurement commit) is the registration record, as for
  Rounds 3–5 (`gpu_energy_r3_protocol.md`, `gpu_energy_r4_protocol.md`,
  `gpu_energy_r5_protocol.md`).
- **Context**: the Round-5 Nature Electronics review fixed **3.3 Significance =
  4.0** and **3.4 Clarity = 4.0** and left the sentence-level gaps itemised in
  `paper/submission/gpu_energy_r6_audit.md`. The Round-5 evidence is a list of
  individual blocks (host CPU, 2.7B/6.7B, batch, KV, idle crossover, boundary
  table); the review asks for (i) a reusable, falsifiable *law* rather than a
  benchmark collection, (ii) the serving operating point with batch and context
  (Round-5 KV test was batch 1, S≤2048 and flat), (iii) a **second model
  family** for the efficiency coefficient and projection error, (iv) a second
  measurement session for reproducibility, and (v) a rewritten, less dense
  article with the headline evidence *in the main display items*.
- **Ethics**: every value written is measured on the device; no fabricated or
  modelled value, no invented DOI, no device/circuit/silicon fabrication claim.
  Failed blocks, OOM fallbacks, permission walls and negative results are
  recorded as measured. `machine_shape` stays `NvidiaTeslaT4`. No portal login
  or submission is performed. The temporary Kaggle API token
  `pickle-orion-ne-r6-20261224` is captured into vault `KAGGLE_API_TOKEN`,
  used only for the R6 kernels, expired in the Kaggle UI and deleted from the
  vault at the end; `pickle-vigil-2nd-family-20261221` and
  `KAGGLE_AUTH_CODE` are never touched.
- **Hardware**: the same Kaggle Tesla T4 ×2 runtime as Rounds 3–5 (two Tesla
  T4 boards, 16 GB GDDR6 each, 4 MiB L2, 70 W board limit, CC 7.5) plus its
  x86 host CPU. Driver, clocks, power-limit read-back, host CPU/RAM and RAPL
  presence are recorded in `run_info_r6_t4.json`.

## C0 — Environment capability check (no scientific data)

Recorded before any timed block: devices, driver, power-limit read-back and
attempted change (`nvidia-smi -pl 60`, lock clocks — exact output recorded),
host CPU model, logical cores, host RAM, L3 size, host RAPL presence
(`/sys/class/powercap/intel-rapl*/energy_uj`), library versions
(`torch`, `transformers`, `accelerate`, `numpy`), and the Hugging Face
revision SHAs of every checkpoint actually loaded.

## Z1 — Unified cross-architecture design law (analysis on committed records only; no new GPU)

Analysis script `code/experiments/analyze_gpu_energy_r6.py` reads the committed
raw records of Rounds 4 and 5 (`code/results/gpu_energy_r4/…`,
`code/results/gpu_energy_r5/…`), the Round-6 records, and the committed
machine constants (R4 X1 measured link bandwidths and per-bit energies; R2/R3
measured streaming bandwidth; R4/R5 measured per-session idle power). It
builds one operating-point table:

- per point: model, parameter family (OPT, Qwen2.5), precision
  (`fp32`/`fp16`), phase (`prefill`/`decode`), policy, offloaded fraction `f`,
  batch `B`, context `S`, tokens per step `n_tok`, decoder parameter count
  `N_dec`, decoder weight bytes `W_dec`, KV bytes per step, transferred bytes
  `D`, isolated `T_comp` and `T_transfer`, measured step time `T_step`,
  measured step energy `E_step`, and per-session idle power `P_idle`.
- inputs that are *machine constants* (never fitted to the point being
  predicted): measured pinned host→device bandwidth `B_slow` (R4 X1, 12.34
  GB/s), measured device streaming bandwidth `B_fast` (R2/R3), datasheet peak
  `F_peak` (T4 fp16 65 TFLOPS, fp32 8.1 TFLOPS), measured KV bytes per token
  from the checkpoint configuration.

### The law (closed form)

1. **Working set and residency** `W_tot = W_dec + KV(B,S)`, `R_C = C_fast/W_tot`.
2. **Transfer time** `T_transfer = D/B_slow`, with `D = f·W_dec`.
3. **Compute time** `T_comp = max( 2·N_dec·n_tok/A_dtype , bytes_comp/(ψ·B_fast) )`
   where `A_dtype` is the achieved arithmetic throughput (fp16, fp32 fitted
   globally) and `ψ` the achieved streaming fraction; `bytes_comp = W_dec + KV`.
4. **Overlap ratio** `R_B = T_comp/T_transfer`.
5. **Latency** `T_step^sync = T_comp + T_transfer` (additive bound),
   `T_step^overlap ≥ max(T_comp, T_transfer)` (lower bound).
6. **Energy** `E_step = P_idle·T_step + e_flop(dtype)·2·N_dec·n_tok +
   e_mem·(W_dec + KV + D)` with global `e_flop(fp16)`, `e_flop(fp32)`, `e_mem`.
7. **Offload boundary** (where coordination begins, `R_B=1`):
   `f* = 1 − T_comp·B_slow/W_dec`.
8. **KV transition boundary** (weight-dominated → KV-dominated):
   `(B·S)* = W_dec/kv_bytes_per_token`.
9. **Second-package energy crossover** (Round-5 law, reused):
   `s* = 2/[1−(γ−1)φ]`, `φ = E_dyn,1/(P_idle T_1)`, `γ = E_dyn,2/E_dyn,1`.

### Cross-validation (fixed before running)

- **Leave-One-Model-Out (LOMO)**: fit the global constants on all points
  except one *model checkpoint group* (OPT-350M, OPT-1.3B, OPT-2.7B,
  OPT-6.7B, Qwen2.5-1.5B, Qwen2.5-3B when present), predict the held-out
  group; report median and max absolute relative error for `T_comp`, `T_step`,
  `E_step` and `R_B`.
- **Leave-One-Regime-Out (LORO)**: hold out a whole regime (resident prefill,
  offloaded prefill, resident decode, offloaded decode, batched decode,
  host-CPU architecture) and repeat.
- **Boundary classification**: for every measured offloaded point with `f>0`
  and both `T_comp` and `T_transfer`, check `R_B ≥ 1` iff `f ≥ f*`; report
  agreement count.
- **Energy crossover**: predicted vs measured `E_2/E_1` on the R4 X2 records
  with the Round-5 and Round-6 per-session idle powers.

- **Z1-H1 (prefill efficiency)**: achieved fp16 prefill throughput is
  consistent across OPT and Qwen2.5 within ±35%.
- **Z1-H2 (energy law)**: LOMO median relative energy error ≤ 20%.
- **Z1-H3 (boundary)**: `f*` classification agrees on ≥ 90% of measured points.
- **Z1-H4 (KV boundary)**: Z2 measured step time grows with KV bytes and
  crosses weight dominance near `(B·S)*`.

## Z2 — Batched KV-cache decode grid: `facebook/opt-1.3b` fp16, one T4

- **Why OPT-1.3B fp16**: multi-head attention gives `kv_bytes_per_token =
  2·24·2048·2 = 196,608 B`, so `(B·S)* = W_dec/kv = 2.42 GB/196.6 KB ≈ 12,300`
  tokens — reachable inside `S ≤ 2048` (OPT learned positional embeddings cap
  `max_position_embeddings = 2048`) and `B ≤ 16` with 16 GB.
- **Grid (B,S)**: (1,128), (1,512), (1,2048), (4,512), (4,1024), (4,2048),
  (8,1024), (8,2048), (16,1024), (16,2048). All points are attempted in this
  order; a CUDA OOM is caught per point, emptied, and recorded verbatim (no
  silent substitution).
- **Policies**: `resident` and `sync_pinned` with `f = 0.5` (12 of 24 decoder
  layers host-pinned fp16); weights fp16, KV fp16.
- **Per point**: one 512-token-style prefill builds a KV cache of length `S`
  at batch `B`; the cache is then decoded `D` consecutive single-token steps
  per window with the Round-5 adaptive window `D = clamp(ceil(2.0 s/t_token),
  16, 128)`. Windows reuse the same pre-built cache by cropping it back to
  length `S` after each window (method recorded; if cropping is not available
  or does not restore logits the window rebuilds the cache and the method is
  recorded as `rebuild`) — the cache-reallocation path actually executed is
  recorded per point. 3 warm-up steps, 10 windows per point.
- **Isolated times**: `T_comp` = one full-model resident decode step at the
  same `(B,S)` (all layers resident, a separate resident cache copy);
  `T_transfer` = isolated copy of the 12 host-pinned layers; `R_B = T_comp/T_transfer`.
- **Logit check**: last-position logits at step `D` against the resident
  reference at the same `(B,S)` (tolerance 1e-3); `logit_valid_frac` reported.
- **Recorded per window**: step time, step energy, energy per token, achieved
  bytes/s, KV bytes per step, SM clock samples, power samples, PCIe counters.
- **Predictions**:
  - **Z2-H1**: at fixed `B`, measured `T_step` increases with `S` once KV
    bytes are a non-negligible share of `W_dec`; the KV share of the streamed
    bytes `KV/(W_dec+KV)` explains the growth of the resident step time.
  - **Z2-H2**: `R_B(B,S)` increases with `B·S`; report the maximum measured
    `R_B` and whether it crosses 1 within the reachable 16 GB grid (a negative
    result is recorded as measured, with the boundary condition expressed in
    the law).
  - **Z2-H3**: energy per token decreases with `B` while weights dominate and
    the KV share is small; report the measured turning point.

## Z3a — Second model family: `Qwen/Qwen2.5-1.5B` fp16 (fallback `Qwen/Qwen2.5-3B`), one T4

- Architecture: GQA (2 KV heads), SwiGLU, RMSNorm, RoPE — a decoder family
  structurally different from OPT (MHA, ReLU, learned positions, LayerNorm).
- Points (same probe path as Round-5 `_run_scale_model`): `resident` prefill
  (T=512) and decode (adaptive window), `sync_pinned` f=0.5 prefill and
  decode, `overlap_pinned` f=0.5 prefill. 3 warm-ups, 10 windows. Logits
  against the fp16 resident reference.
- If the 1.5B checkpoint fails to load, `Qwen/Qwen2.5-3B` is tried with the
  same points; every failure text is recorded.
- **Z3a-H1**: the measured fp16 prefill compute efficiency
  `κ = 2·N_dec·T/(T_comp·F_peak)` lies within ±35% of the OPT fp16 median
  (≈0.25) — i.e. the efficiency coefficient used to correct the 70B
  projection transfers to a second family.
- **Z3a-H2**: the residency direction holds (sync offloaded step latency >
  resident) with logits exact within tolerance.
- **Z3a-H3**: measured `T_transfer` agrees with `D/B_slow` (measured pinned
  link) within ±15%.

## Z3b — Second-session reproducibility: idle power and OPT-2.7B/6.7B anchors, fresh R6 session

- Measured in the **same fresh R6 kernel run** after a 20 s settle, both
  boards idle: 3 blocks × 10 s idle power (power.draw every 0.05 s and the
  cumulative energy counter), as Round-5 Y4c.
- Re-measured with the identical Round-5 scale probe code and specs:
  `facebook/opt-2.7b` and `facebook/opt-6.7b` fp16, resident and
  `sync_pinned` f=0.5, prefill (T=512) and decode (adaptive window); logits
  checked.
- **Z3b-H1**: every anchor is reported with its R5→R6 relative difference;
  session-to-session spread (max relative difference, and half-range/mean) is
  the reproducibility statement. No threshold is forced: the measured spread
  is reported as is.
- **Z3b-H2**: `s*` recomputed on the R4 X2 records with the Round-6
  `P_idle` is reported next to the Round-5 value; expected shift follows the
  measured idle power difference.

## Z4 — TPU v5e-8 quick capability re-check

A capability kernel `geunsiklim/orion-r6-tpu-cap` (`enable_tpu: true`,
`machine_shape: TpuV5E8`, no data block) is submitted once. Its status is
checked at most twice while the R6 session runs and once at the end; if the
kernel remains `QUEUED` without allocation the status text is recorded
verbatim and no further waiting is done.

## Sessions and statistics

- One fresh kernel run (`r6_t4`), script `code/experiments/gpu_energy_r6_probe.py`;
  its SHA-256, device, driver, checkpoint revisions and grids are recorded in
  `run_info_r6_t4.json`. A smoke kernel (`--smoke`, never used as data)
  checks the code path first.
- Per-window raw JSONL for every block; 95% percentile bootstrap confidence
  interval (10,000 resamples, seed 20261224) over windows per point; mean ±
  sample s.d. with n and session tag; warm-up steps discarded.
- Negative or null outcomes are recorded as measured.

## Analysis outputs

`code/experiments/analyze_gpu_energy_r6.py` reads the committed raw records
only and writes `code/results/gpu_energy_r6/summary.json`, the main macros
`paper/generated_gpu_energy_r6.tex`, the SI tables
`paper/generated_gpu_energy_r6_*.tex`, and the integrated main figure
`paper/figures/orion_design_law.png` (measured records and labelled
literature/datasheet constants only).

## What this does not establish

- No device, circuit, silicon or interposer was fabricated; no HBM2 device was
  measured; host CPU energy is not reported (no RAPL domain).
- One T4×2 PCIe topology; one host CPU; two measurement sessions (R5 and R6).
- OPT positional embeddings cap `S ≤ 2048`; the batched grid uses one model
  (OPT-1.3B fp16) and one offload fraction (`f=0.5`).
- Qwen2.5-1.5B/3B is a third-party released checkpoint in fp16 only; the 70B
  corrected projection remains a projection.
- No production serving stack, no request queueing, no multi-node fabric.

## Post-measurement analysis correction (2026-12-24, analysis only; grids unchanged)

The boundary algebra in Z1 item 7 above was written with an inverted sign:
it stated `f* = 1 − T_comp B_slow/W_dec`. From
`R_B = T_comp/(f·W_dec/B_slow) = (T_comp·B_slow/W_dec)/f`, the overlap ratio
reaches 1 at

    f* = T_comp · B_slow / W_dec,        R_B >= 1 iff f <= f*,

and the offloaded fraction is the measured `f = D/W_dec` (0 for a resident
point). Coordination dominates when *little* is offloaded (transfer small,
`R_B` large) and the link can be hidden when `f > f*`. The analysis script
(`code/experiments/analyze_gpu_energy_r6.py`) and the manuscript use this
correct closed form; no measurement grid, recorded value or acceptance
criterion changes. This note is added after the measurement session started and
is recorded as a correction, not a pre-measurement amendment.

---

## Post-session correction and amendment (2026-12-24, written after the first Round-6 session and before the corrected session `r6b_t4`)

**What was found.** Re-analysis of the first Round-6 session
(`geunsiklim/orion-r6-t4`, 386 records) found that its decode steps did **not
use the KV cache**: the Kaggle runtime ships `transformers` 5.20.2, where the
cache argument of `OPTForCausalLM.forward` is named `past_key_values` and a
`cache=` keyword is accepted silently through `**kwargs` and ignored. A local
check on the same library version reproduced it: `cache=` returned logits
identical to a forward without cache and left the cache length unchanged,
whereas `past_key_values=` grew the cache and changed the logits. The same
helper (`_model_logits`, `try cache= … except TypeError: past_key_values=`)
was used in the Round-5 probe for the decode blocks Y2, Y3b and Y4b and in the
Round-4 probe for its decode rows (`X4`), so their decode steps were also
single-token forwards without cache. Because the reference logits used the same
path, every logit check passed (0 difference) and the defect was invisible in
self-consistency checks. Evidence from the first session consistent with the
defect: resident decode step time was flat at 15.0--15.9 ms for every
$B\in\{1,4,8,16\}$ and $S\in\{128,2048\}$ (nominal bytes $(W+\mathrm{KV})$ per
step imply 574 GB/s at the largest point, above the 277 GB/s measured streaming
bandwidth and the 320 GB/s device specification), and the nominal KV sweep of
Round-5 was flat because the cache was never read.

**What is affected.** (i) All decode records of the first Round-6 session
(Z2 grid, Z3a decode, Z3b decode) — kept in the repository as measured but
labelled `decode_path: uncached` and excluded from the cached-decode evidence;
its *prefill* records (Z3a and Z3b resident/offloaded prefill) do not use a
cache and remain valid. (ii) Round-5 decode records: Y4b KV-cache sweep (KV
share up to 25\% of bytes — its flat conclusion was an artefact of the defect
and is withdrawn), Y3b decode capacity-limited grid, and Y2 scale decode (KV share
2--4\% at $S=512$; they measured single-token resident/offloaded forwards).
(iii) Round-4 decode rows (OPT-1.3B fp32 decode, KV share 4\% at $S=512$).

**Correction (preregistered before the corrected session).**
1. `_model_logits` and `_forward_last` in
   `code/experiments/gpu_energy_r6_probe.py` now try `past_key_values` first
   and *accept a call only if the cache length grew by the number of input
   tokens*; otherwise the call is rejected (loud failure). The Z2 point record
   stores `cache_len_after_restore` and `cache_len_after_ref_decode`.
2. A second session (`geunsiklim/orion-r6b-t4`, new runtime, tagged session
   `r6b_t4`) re-runs, with the corrected probe and the **same legends/grids as
   registered above**: Z2 (10 `(B,S)` points x 2 policies), Z3a (Qwen2.5-1.5B),
   Z3b (idle power and OPT-2.7B/6.7B anchors), and additionally **Z3C**:
   the Round-5 decode blocks Y3 (gap grid) and Y4 (batch and KV-cache sweeps,
   idle power) re-measured through the corrected cache path so that the
   affected Round-5 statements can be corrected with measured data.
3. Analysis rule: for decode evidence the corrected session replaces the
   uncached records (same grid); the uncached records remain in the archive,
   labelled, and no statement rests on them.
4. Everything else (grids, criteria, failure rule, hardware, ethics) is
   unchanged. The correction is a defect report and re-registration of the
   same measurement, not a change of criteria.

**Second correction (attempt 1 of the corrected session, 2026-12-24).** The
first attempt of `orion-r6b-t4` failed at the Z2 point $B=1,S=2048$ with a
CUDA device-side assert (`srcIndex < srcSelectDimSize`): with the cache
finally read, decode steps pass position 2048 and the learned positional
embedding of OPT has 2048 entries, so the embedding lookup went out of range
(the same-scheme reference generation had hit it too, and the poisoned CUDA
context failed every later point; no records were written). Fix: cached
steps pass explicit `position_ids` clamped to
`max_position_embeddings - 1` (the clamp selects only an embedding row; the
attention over the cache is unchanged, logits are still checked against the
reference, and the clamp is recorded as `position_ids_mode` in the run info).
The corrected session is re-run with the same grids and the same analysis
rules; the failed attempt is recorded here and in the audit.
