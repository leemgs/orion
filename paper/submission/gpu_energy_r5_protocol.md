# Round-5 measurements: a second architecture (host CPU), industrial-scale
# checkpoints (2.7B and 7B-class), the two Round-4 protocol gaps, batch and
# KV-cache movement of (R_C, R_B), the idle-power energy crossover, and an
# energy-versus-bandwidth-density boundary — preregistered protocol

- **Registered**: 2026-12-24 (Asia/Seoul), committed to the repository **before**
  any Round-5 measurement was collected. The commit history (this protocol
  commit before the measurement commit) is the registration record, as for
  `disk_tier_protocol.md`, `gpu_energy_protocol.md`, `gpu_energy_r3_protocol.md`
  and `gpu_energy_r4_protocol.md`.
- **Context**: the Round-4 Nature Electronics review (3.3 Significance = 3.5)
  left five actionable gaps stated sentence by sentence: no second-architecture
  measurement, no measured model above 1.32 B parameters, the two Round-4
  protocol gaps (no timed fp16 resident prefill point; no decode point below
  $\theta_C$), no quantification of the dual-package energy loss through the
  idle power floor, and no circuit/packaging quantitative link beyond the
  datasheet design map. A device, circuit, silicon or interposer cannot be
  fabricated here, and HBM2 hardware is retired; the protocol therefore
  classifies every Round-4 statement as *measurable*, *literature/analytical*
  or *hardware limitation* (`paper/submission/gpu_energy_r5_significance_audit.md`)
  and measures only what the same Kaggle runtime can genuinely measure, plus
  analysis built on committed measured coefficients and published literature
  constants (labelled as such).
- **Ethics**: every value written is measured on the device. No fabricated or
  modelled values; failed blocks, permission walls, OOM fallbacks, absent host
  RAPL domains and negative results are recorded as measured.
  `machine_shape` stays `NvidiaTeslaT4`; no portal login or submission is
  performed. The temporary Kaggle API token is expired in the UI and deleted
  from the vault at the end of the session.
- **Hardware**: the same Kaggle Tesla T4 $\times$2 runtime as Rounds 3–4 (two
  Tesla T4 boards, 16 GB GDDR6 each, 4 MiB L2, 70 W board limit, CC 7.5) plus
  its x86 host CPU and host DRAM, used here as the second architecture for Y1.
  CPU model, logical cores, host RAM and L3 size are recorded verbatim in
  `run_info_r5_t4.json`.

## C0 — Environment capability check (no scientific data)

Recorded before any timed block: devices, driver, power limit read-back; host
CPU model (`/proc/cpuinfo`), logical cores, host RAM (`/proc/meminfo`), L3 cache
size, disk free space; presence of any host RAPL energy file
(`/sys/class/powercap/intel-rapl*/energy_uj`) and any other readable host
energy counter; `transformers`/`accelerate`/`numpy` versions; attempt to change
the board power limit (`nvidia-smi -pl 60`, NVML
`nvmlDeviceSetPowerManagementLimit`) with exact output recorded. A separate
capability kernel with `enable_tpu: true`, `machine_shape: "TpuV5E8"`
(`geunsiklim/orion-r5-tpu-cap`) records whether a TPU v5e-8 our account can be
allocated and which TPU runtime is present; whatever it returns (allocation
failure, missing runtime, or success) is recorded verbatim.

## Y1 — Second architecture: x86 host CPU and host DRAM (same runtime)

The GPU is left idle for this block; the CPU performs all work.

1. **Host memory hierarchy** (numpy float32): copy (`b = a.copy()`) and triad
   (`a = b + s*c`) on working sets of 1, 8, 64 and 512 MiB (cache-resident to
   DRAM); 3 warm-ups, 10 timed windows per point (~1 s each); payload
   bandwidth = (bytes read + bytes written)/window time (copy 2 arrays, triad
   3 arrays). Also record `torch.get_num_threads()` and the default thread
   count.
2. **CPU inference of a released checkpoint**: `facebook/opt-350m` fp32 on the
   CPU, prefill over $T=512$ tokens with `torch.set_num_threads(1)` and with
   the default (all logical cores), and autoregressive decode (512-token
   prefill with KV cache, then 32 consecutive single-token steps) at the
   default thread count; 3 warm-ups, 10 windows per point (one forward per
   window, host wall time around a synchronised call); last-position logits
   versus the single-thread reference (max abs diff; exact equality expected
   up to thread reduction order — recorded, not forced).
3. **Coordinates**: $T_{\mathrm{comp}}$ is the CPU step time itself (there is
   no separate transfer stage inside the CPU); the achieved weight-streaming
   rate is decoder weight bytes / step time and is compared with the measured
   host DRAM bandwidth.
4. **Energy**: host CPU/RAM energy is reported **only if** a host RAPL energy
   file is readable; when it is absent (expected, as recorded in Round 4), no
   CPU energy value is reported. GPU board idle power during the CPU block is
   recorded as context only.

- **Y1-H1**: the CPU's achieved weight-streaming rate is below the measured
  host DRAM copy bandwidth (DRAM-streaming bound); report the measured
  fraction.

## Y2 — Industrial-scale released checkpoints (2.7 B and 7 B-class, fp16)

**Y2a — `facebook/opt-2.7b`** (32 layers, $d=2560$; fallback `gpt2-xl`), fp16
weights on a single T4, $T=512$ prefill, autoregressive decode after a
512-token prefill with a pilot-calibrated decode window of 16–128 consecutive
single-token steps (see the decode-window amendment below):

- `resident` (single board, weights fp16) prefill and decode;
- `sync_pinned` and `overlap_pinned` at $f=0.5$ (16 of 32 layers host-pinned
  fp16, working shells fp16), prefill; `sync_pinned` and `overlap_pinned`
  $f=0.5$ decode.

**Y2b — `facebook/opt-6.7b`** (32 layers, $d=4096$, 6.7 B parameters; 7 B-class;
fallbacks in order `Qwen/Qwen2.5-7B`, `Qwen/Qwen2.5-3B`), fp16 weights,
$T=512$ prefill, decode with the same pilot-calibrated window:

> **Pre-measurement amendment (2026-12-24, before any Round-5 data was
> collected)**: the original order named `Qwen/Qwen2.5-7B` first. Its fp16
> weights are 15.2 GB against a 16.0 GB (15.0 GiB usable) T4, leaving under
> 1 GiB for the CUDA context, logits and two working shells, so a single-board
> placement with offloading would very likely fail to allocate. `facebook/opt-6.7b`
> (13.7 GB fp16) is still a 7 B-class released checkpoint and fits the
> single-board placement with working shells; `Qwen/Qwen2.5-7B` remains the
> first fallback (and, if it only fits a two-board placement, is recorded as
> placement `two_board` with resident points only).

- placement: single T4 first (`device_map="cuda:0"`, `dtype=fp16`,
  `low_cpu_mem_usage`); if CUDA OOM occurs, a two-board layer shard
  (`device_map="auto"`, recorded as placement `two_board`, the 32 GB pair used
  as the fast pool) and the error text are recorded;
- `resident` prefill and decode;
- `sync_pinned` and `overlap_pinned` at $f=0.5$ prefill; `sync_pinned` $f=0.5$
  decode (only when the single-board placement succeeds; a two-board fallback
  records resident points only and the reason).

Every point: 3 warm-ups, 10 windows, isolated resident $T_{\mathrm{comp}}$,
isolated transfer $T_{\mathrm{transfer}}$ of the offloaded layers,
$R_C$ = resident fraction, $R_B = T_{\mathrm{comp}}/T_{\mathrm{transfer}}$,
step latency, board energy, J/token, bytes transferred per step, parameters,
decoder weight bytes, peak allocated device memory, and last-position logits
against the same-precision resident reference (tolerance $10^{-3}$).

- **Y2-H1 (projection test)**: for the 7 B-class checkpoint, the measured
  resident prefill latency, offloaded $T_{\mathrm{transfer}}$, offloaded $R_B$
  and step energy are compared with the Round-4 X6 projection formula
  ($T_{\mathrm{comp}} = 2N T_{\mathrm{tok}}/F$ at the datasheet 65 TFLOPS fp16;
  $T_{\mathrm{transfer}} = D/B_{\mathrm{pinned}}$ with the measured pinned
  host copy 12.3 GB/s). Relative errors for each component are reported as a
  projection-error estimate (the projection is analytical; the error is
  measured).

## Y3 — Round-4 protocol gaps on `facebook/opt-1.3b`

**Y3a — fp16 resident prefill (timed point)**: `facebook/opt-1.3b` fp16
resident on one T4, $T=512$ prefill, 10 windows, step time, energy per step and
per token, logits against the fp16 resident reference forward (max abs diff).

**Y3b — decode capacity-limited grid (fp32)**: resident and `sync_pinned` at
$f\in\{0,0.25,0.5,0.75\}$, `overlap_pinned` at $f\in\{0.25,0.5\}$; each window
builds a fresh 512-token KV cache with the policy installed, then runs a
pilot-calibrated window of 16–128 consecutive single-token decode steps over the
fixed greedy token sequence; 10 windows per point; $T_{\mathrm{comp}}$ = isolated resident one-token decode,
$T_{\mathrm{transfer}}$ = isolated copy of the offloaded layers, $R_B$, step
latency and energy per token, logits at step 32 against the resident reference.

- **Y3-H1**: in decode, the mean latency of the capacity-limited points
  ($f<0.5$) exceeds the resident mean latency (this formally evaluates the
  Round-4 X4-H2 criterion that the Round-4 grid could not); report the ratio.

## Y4 — Batch size, KV-cache growth and the idle-power energy crossover

**Y4a — batch sweep**: `facebook/opt-350m` fp32, $T=512$, batch
$B\in\{1,2,4,8\}$, policies `resident`, `sync_pinned` $f=0.5$ and
`overlap_pinned` $f=0.5$; 10 windows per point; isolated resident
$T_{\mathrm{comp}}(B)$ at the same batch, isolated transfer of the 12 offloaded
layers, $R_B$, step latency, step energy per token ($E_{\mathrm{step}}/(B T)$),
logits at the last position against the resident reference at the same batch.

- **Y4-H1**: $T_{\mathrm{transfer}}$ is independent of batch, while
  $T_{\mathrm{comp}}$ and $R_B$ grow with $B$; the smallest measured batch at
  which the mean measured $R_B$ crosses 1 is reported (compute intensity
  recovery).

**Y4b — KV-cache growth**: `facebook/opt-350m` fp32, batch 1, decode with
prompt length $S\in\{128,512,1024,2048\}$ (pilot-calibrated 16–128 decode steps
per window), policies
`resident` and `sync_pinned` $f=0.5$; 10 windows per point; record per-step
latency, energy per token, isolated resident $T_{\mathrm{comp}}(S)$, $R_B$ and
the KV-cache bytes per step $2 \times n_{\mathrm{layers}} \times
(n_{\mathrm{heads}} d_{\mathrm{head}}) \times S \times 4$ (K and V).

- **Y4-H2 (idle-power crossover law)**: each board's idle power $P_{\mathrm{idle}}$
  is measured directly (3 blocks of 10 s, power.draw every 0.05 s plus the
  cumulative energy counter, both boards idle and synchronised). The analysis
  fits the two-package energy model $E_k = k P_{\mathrm{idle}} T_k + E_{\mathrm{dyn},k}$
  (idle share subtracted with the measured $P_{\mathrm{idle}}$) and evaluates
  the closed-form crossover speedup
  $s^* = 2 / [1 - (\gamma - 1)\phi]$ with
  $\phi = E_{\mathrm{dyn},1}/(P_{\mathrm{idle}} T_1)$ and
  $\gamma = E_{\mathrm{dyn},2}/E_{\mathrm{dyn},1}$
  on the committed Round-4 X2 records (OPT-350M: single-board resident vs
  dual-package shard) and on the Round-4 X1 dual-board copy when available;
  predicted versus measured $E_2/E_1$ is reported as a fit error.

## Pre-measurement amendment: pilot-calibrated decode windows (2026-12-24)

In the smoke-test runs (never used as data) a 45–60 ms decode window returned
zero or quantized increments of the NVML cumulative energy counter, because the
counter is updated coarsely. Before any measurement session was run, the decode
windows of Y2, Y3b and Y4b were changed from fixed step counts (16 or 32) to a
pilot-calibrated step count: after timing 4 decode tokens, the window runs
$D=\mathrm{clamp}(\lceil 2.0\,\mathrm{s}/t_{\mathrm{token}}\rceil,16,128)$
consecutive decode steps, so that every window lasts at least about 2 s (twice the ~1 s prefill
windows, for a wider margin over the counter update interval). The greedy
reference sequence and the per-step reference logits are computed for 128 steps,
and the logit check is made at step $D$. The exact $D$ chosen per point is recorded in each raw record
(`decode_steps`, `steps_per_window`) and in `run_info_r5_t4.json`.

## Y5 — Energy-versus-bandwidth-density design boundary (analysis only; no GPU)

Computed in the analysis script from committed measured coefficients (Round-4
X1 links; Round-2/3 streaming measurements in the committed summaries; Y1 host
DRAM copy) and the published constants already in
`code/results/hardware_context/hardware_tiers.json` (Horowitz 2014 on-die SRAM
0.16–1.6 pJ/bit and off-chip DRAM I/O 10–20 pJ/bit; O'Connor 2017 HBM2
3.9 pJ/bit; vendor datasheet bandwidths: HBM3 3,350, HBM3e 4,800, NVLink 900,
PCIe Gen4 x16 32, PCIe Gen5 x16 63, LPDDR5 204.8 GB/s). Each row is labelled
`measured` or `literature/datasheet`. Columns: tier/link class, bandwidth
(GB/s), energy per bit (pJ/bit), time to move one 14 GB fp16 7 B weight pass
(ms), and energy of that pass (J).

- **Y5-H1**: the per-bit energy of on-package memory links (literature) is at
  least an order of magnitude below the measured host/board PCIe path; the
  boundary values are reported with their sources and the table states
  explicitly that no device, circuit, silicon or interposer was fabricated.

## Sessions and statistics

- One fresh kernel run (`r5_t4`), script `code/experiments/gpu_energy_r5_probe.py`;
  its SHA-256, device, driver, CPU, checkpoint revisions and grids are recorded
  in `run_info_r5_t4.json`. A smoke kernel (`--smoke`, never used as data)
  checks the code path first.
- Per-window raw JSONL for every block; 95% percentile bootstrap confidence
  interval (10,000 resamples, seed 20261224) over windows per point; mean ±
  sample s.d. with $n$ and session tag. Warm-up steps are discarded.
- Negative or null outcomes (TPU unavailable, CPU OOM, permission walls,
  missing RAPL, dtype or model-load failures) are recorded as measured.

## Analysis outputs

`code/experiments/analyze_gpu_energy_r5.py` reads the committed raw records
only and writes `code/results/gpu_energy_r5/summary.json`, the main-text macros
`paper/generated_gpu_energy_r5.tex`, and the SI tables
`paper/generated_gpu_energy_r5_cpu_table.tex`,
`paper/generated_gpu_energy_r5_scale_table.tex`,
`paper/generated_gpu_energy_r5_gap_table.tex`,
`paper/generated_gpu_energy_r5_batch_table.tex`,
`paper/generated_gpu_energy_r5_kv_table.tex`,
`paper/generated_gpu_energy_r5_crossover_table.tex` and
`paper/generated_gpu_energy_r5_boundary_table.tex`.

## What this does not establish

- No device, circuit, silicon or interposer was fabricated; no HBM2 device was
  measured; the second architecture is the x86 host CPU of the same runtime
  (latency only when host RAPL is absent), not an HBM-equipped accelerator.
- Board-level NVML energy only for the GPU; host CPU/DRAM energy only if a host
  RAPL energy file is readable.
- One GPU architecture family (Tesla T4, GDDR6), one board-to-board topology
  (PCIe), released checkpoints up to the largest that fits the single-board or
  two-board runtime, batch 1 except Y4a, fp16/fp32; no production serving
  stack, no integer tensor-core kernel, no multi-node fabric.
- 70 B models remain an analytical datasheet projection.
