# Round-3 measurements: second accelerator architecture, board-level
# decomposition, and real-checkpoint offloading — preregistered protocol

- **Registered**: 2026-12-24 (Asia/Seoul), committed to the repository **before**
  any Round-3 measurement was collected. The commit history (this protocol
  commit before the measurement commit) is the registration record, as for
  `disk_tier_protocol.md` and `gpu_energy_protocol.md`.
- **Context**: Round-2 reviewers asked for (W1-a) a second accelerator
  architecture (HBM2 vs GDDR6), (W1-b) board-level energy decomposition and
  auxiliary counters, (W1-c/W3-a) a real open-weight checkpoint with real
  offloading policies, and (W3-b) cross-device / cross-workload coordinate
  transfer with prediction-error analysis. This protocol fixes every grid,
  criterion and availability rule before those measurements are taken.
- **Resolved open question on primary device**: the Kaggle free GPU runtime is
  asked for an NVIDIA Tesla P100 (16 GB HBM2) via `machine_shape:
  NvidiaTeslaP100`. What the scheduler actually provides is recorded verbatim
  in the run information file; no HBM2 result is reported unless a P100 (or
  another HBM-bearing device) is actually the measured device.
- **Ethics**: every value written is measured on the device. No fabricated or
  modelled values; failed blocks, permission walls and negative results are
  recorded as measured.

## C0 — Environment capability check (no scientific data)

Recorded before any timed block and committed with the run:

- CUDA device count, per-device name, total memory, L2 cache size, compute
  capability (NVML `nvmlDeviceGetCudaComputeCapability`), NVML driver version,
  power limit, current/maximum PCIe link generation and width.
- Support probes: `nvmlDeviceGetTotalEnergyConsumption` (two reads),
  `nvmlDeviceGetPowerUsage`, `nvmlDeviceGetPcieThroughput` (RX/TX bytes),
  `nvmlDeviceGetClockInfo` (SM, memory).
- Host energy: existence and readability of `/sys/class/powercap/intel-rapl*`
  (domain names, `energy_uj` read attempt with the exact error string if
  permission is denied or the file is absent). Also `/proc/cpuinfo` model name.
- Python library availability: `torch` version/CUDA, `pynvml`, `transformers`,
  `accelerate`, `huggingface_hub`; and whether `huggingface.co` is reachable
  (HTTP status).

## Device availability rule (fixed before measurement)

1. **P100 request**: push one kernel with `machine_shape: NvidiaTeslaP100`.
   - If the scheduler provides a P100 (device name contains `P100`), run the
     full device battery below and tag the run `r3_p100`.
   - If the push is rejected or the scheduler provides any other device, record
     the exact response / device name and do **not** report HBM2 numbers.
2. **T4 battery**: one kernel with `machine_shape: NvidiaTeslaT4`, tagged
   `r3_t4`, runs every block below (P1, P1b, P2, P3, D, G1, M1).
3. **Fallback for the second architecture** when no P100 is available: execute
   G1 (T4×2 multi-GPU topology and concurrent-board streaming) plus P1b
   (float16 vs float32 streaming and H2D sensitivity) on the T4 and report
   them as a topology/sensitivity substitute, explicitly not an HBM2
   comparison.
4. If NVML energy counters are unsupported on the provided device, record the
   error; where `power.draw` remains readable, the trapezoidal power integral
   becomes the reported window energy and is labelled as such (no silent
   substitution).

## Blocks (all values measured; raw per-window JSONL)

### P1 — Device-memory streaming across the cache boundary (unchanged from Round 2)

Float32 buffers of size $S\in\{1,2,4,8,16,32,64,128,256,512\}$ MiB;
`torch.sum(buf)`, 3 warm-up reads, 10 timed windows per size, size order
shuffled with seed 20261224, window ~1 s from a pilot. Metrics: CUDA-event
window time, achieved bandwidth, gross and idle-subtracted energy per bit.

### P1b — dtype sensitivity (T4 fallback sensitivity block; also run on P100)

512 MiB buffers in float16 and float32, `torch.sum` with the same repeat
calibration (window ~1 s), 3 warm-up, 10 windows. Same metrics as P1.

### P2 — Host→device copies over PCIe (unchanged from Round 2, plus PCIe counter)

Pinned and pageable host sources, $S\in\{4,16,64,256,512\}$ MiB, 3 warm-up,
10 timed windows, same metrics as Round 2. The background sampler additionally
records NVML PCIe RX/TX throughput (kB/s) at ~50 ms during every window.

### P3 — Layered probe across $(R_C,R_B)$ with the fixed policy set (unchanged from Round 2)

$d=2048$, 24 layers, batch 8, float32, seed 20261224. Sweep A: resident
fractions $f\in\{0,0.1,0.2,0.3,0.4,0.5,0.6,0.75,0.9,1.0\}$ at
`comp_repeats=1` with policies `sync_pageable`, `sync_pinned`,
`overlap_pinned` plus `resident`. Sweep B: $f=0.6$, `comp_repeats`
$\in\{1,2,4,6,8,12,16,24\}$, policies `sync_pinned`, `overlap_pinned`.
3 warm-up steps, 10 timed windows, $T_{\mathrm{comp}}$ and
$T_{\mathrm{transfer}}$ re-timed in every window, window ≥1 s.

### D — Board-level decomposition and auxiliary counters

- **D1 host energy (RAPL)**: if any `intel-rapl` `energy_uj` domain is
  readable, read host package energy (µJ) before and after every timed window
  and store `host_energy_j` beside the GPU counter. If unreadable, store the
  exact error in `run_info`; no host-energy value is then reported.
- **D2 cross-check**: per window, `energy_trapz_j` (trapezoidal integral of
  `power.draw` samples) against `energy_counter_j` (NVML cumulative counter
  difference). Analysis reports the ratio distribution over all windows.
- **D3 PCIe throughput**: mean NVML RX throughput during P2 windows compared
  with the achieved copy bandwidth (GB/s), and TX throughput during P1.
- **D4 idle stability**: 3-s idle baseline before (cold) and after (warm) the
  session, plus one 3-s idle sample between P2 and P3 (mid, warm), each with
  mean/min/max power and counter-rate watts; analysis reports spread.
- **D5 device state**: power limit, SM/memory clocks, temperature and throttle
  reasons recorded per window (as in Round 2).

### G1 — Multi-GPU topology and concurrent-board streaming

- Per-device PCIe current/max link generation and width, per-device idle power
  (3 s each), device count.
- If device count ≥ 2: concurrent streaming of a 4 MiB and a 512 MiB float32
  buffer on device 0 and device 1 from two threads, each device metered with
  its own NVML handle/counter, 3 warm-up, 10 windows per size; per-device
  bandwidth and energy per bit compared with the single-device P1 points of
  the same session. Also a sequential single-device reference run of the same
  two sizes in the same session (reuse P1).
- If count < 2: record and skip.

### M1 — Real open-weight checkpoint offloading

- **Checkpoint**: `facebook/opt-350m` (released weights; 24 decoder layers,
  $d=1024$, 16 heads, FFN 4096, fp32). The Hugging Face revision hash and the
  config's layer count are recorded in `run_info`. Preregistered fallback if
  the download fails: `gpt2-medium` (24 blocks, $d=1024$); the reason for any
  fallback is recorded.
- **Forward pass**: one *step* is one full decoder forward (all 24 layers,
  self-attention and MLP, causal mask) over a fixed token sequence of length
  $T$ (batch 1, input ids drawn once with seed 20261224), returning logits.
  Embedding and output head stay resident on the GPU for every policy and are
  excluded from the residency count (stated wherever numbers are reported).
  Weights and activations are fp32; `torch.no_grad()`.
- **Policies** (fixed):
  1. `resident` — all 24 decoder layers on the GPU, no copies.
  2. `sync_pageable` — offloaded layers' parameters copied host→device from
     pageable host memory before computing the layer.
  3. `sync_pinned` — the same with pinned host storage.
  4. `overlap_pinned` — double-buffered: a copy stream prefetches the next
     offloaded layer's parameters while the compute stream runs the current
     layer.
  5. `accelerate_auto` (existing-stack reference, run only if `accelerate` is
     importable and dispatch succeeds): `device_map="auto"` with
     `max_memory={0: "300MiB", cpu: "12GiB"}`; the realized layer placement is
     read from `hf_device_map` and the realized $R_C$ reported. Failure is
     recorded, not replaced.
- **Grid**:
  - **M1-A (residency)**: $T=512$ tokens; resident fractions
    $f\in\{0,0.25,0.5,0.75\}$ with all three fixed offloading policies, plus
    the resident point ($f=1$). `accelerate_auto` once at this sequence length.
  - **M1-B ($R_B$)**: $f=0.5$ (12 resident, 12 offloaded layers), $T\in\{64,
    128, 256, 512, 1024, 2048\}$ with `sync_pinned` and `overlap_pinned`, plus
    a `resident` point at every $T$ (for incremental energy).
- **Per window** (3 warm-up steps, 10 timed windows, window ≈1 s from a pilot,
  steps per window capped at 200):
  - $T_{\mathrm{comp}}$: isolated full-resident forward (CUDA events);
  - $T_{\mathrm{transfer}}$: isolated copy of the offloaded layers'
    parameters host→device (CUDA events);
  - $T_{\mathrm{total}}$: end-to-end forward time under the policy (window
    event time / steps);
  - $R_C = n_{\mathrm{resident}}/24$; $R_B = T_{\mathrm{comp}}/T_{\mathrm{transfer}}$
    per window;
  - NVML cumulative-energy difference per step; power samples, clocks,
    temperature; `bytes_transferred` = fp32 parameter bytes of the offloaded
    decoder layers per step;
  - **correctness**: logits of every policy/window compared with the resident
    logits at the same $T$: max absolute difference recorded. A policy point
    is valid only if max abs diff $\le 10^{-3}$; invalid points are reported
    as invalid, not silently dropped.
- **Hypotheses**:
  - **M1-H1 (residency)**: for each policy and device, mean $T_{\mathrm{total}}$
    at capacity-limited points ($f<0.5$) exceeds that at full residency.
  - **M1-H2 (additive)**: for synchronous policies, report the relative error
    of $T_{\mathrm{total}}$ against $T_{\mathrm{comp}}+T_{\mathrm{transfer}}$
    (mean and max per device).
  - **M1-H3 (overlap)**: speed-up of `overlap_pinned` over `sync_pinned`
    against $1+\min(R_B,1/R_B)$; report attainment (achieved/ideal) by $R_B$;
    no pass is forced.
  - **M1-H4 (energy floor)**: incremental step energy (policy minus resident at
    the same $T$) compared with the Eq. (6) floor
    $D_{\mathrm{nr}}\,e_{\mathrm{bit}}$ for the offloaded bytes per step using
    the published 3.9 pJ/bit (HBM2 reference) and 10–20 pJ/bit (off-chip DRAM)
    values; report ratio range and whether measured ≥ floor.
  - **M1-H5 (cross-device)**: the residency direction, additive error and floor
    inequality are compared between devices and workloads (synthetic layered
    probe vs real checkpoint) and reported as a coordinate-transfer table;
    differences are reported, not averaged away.

## Sessions and statistics

- One fresh kernel run per device (`r3_t4`, and `r3_p100` if provided);
  script SHA-256, device, driver, checkpoint revision and grid recorded in
  `run_info_<session>.json`.
- Per-window raw JSONL for every block. 95 % percentile bootstrap confidence
  interval (10,000 resamples, seed 20261224) over windows per point; mean ±
  sample s.d. reported with $n$ and session tag. The existing Round-2 two
  T4 sessions remain the two-session replication for the synthetic probe.
- Negative or null outcomes are recorded as measured.

## Analysis outputs

`code/experiments/analyze_gpu_energy_r3.py` reads the committed raw records
only and writes `code/results/gpu_energy_r3/summary.json`, the main-text
macros (`paper/generated_gpu_energy_r3.tex`) and Supplementary Tables 6–8
(device/auxiliary, real-model policy grid, cross-device coordinate transfer).

## What this does not establish

- Still board-level NVML energy, not chip-only, HBM/GDDR6-interface or
  host-DRAM energy (unless RAPL is actually readable, in which case host
  package energy is reported separately and labelled).
- One real checkpoint (`facebook/opt-350m`), one forward-pass workload, one
  device per architecture; no production serving stack beyond the optional
  `accelerate` reference; no multi-node or population-level hardware claim.
