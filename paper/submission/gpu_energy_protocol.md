# GPU energy telemetry and fixed-policy comparison — preregistered protocol

- **Registered**: 2026-12-24 (Asia/Seoul), committed to the repository **before**
  any GPU energy or policy-latency measurement for this experiment was collected.
  The commit history (protocol commit before the measurement commit) is the
  registration record, as for the two-tier decoding protocol
  (`disk_tier_protocol.md`).
- **Device**: NVIDIA Tesla T4 (16 GB device memory, 4 MiB L2, 70 W board power
  limit), NVIDIA driver 580.178.04, PyTorch CUDA build, one GPU device per
  session (device 0 of the runtime), Kaggle free GPU runtime.
- **Purpose**: (i) measure *board-level* GPU energy per bit for on-chip
  (L2-resident) versus device-memory streaming and for host→device (PCIe)
  transfers; (ii) run a fixed set of offloading policies across the
  $(R_C, R_B)$ coordinate in **two independent sessions**, with warm-up and raw
  per-window records; (iii) test whether the Orion residency and overlap
  predictions hold for the fixed policies and how measured step energy relates
  to the movement floor of Eq. (6).

## Telemetry (all values measured, none modelled)

- **NVML cumulative energy counter** `nvmlDeviceGetTotalEnergyConsumption` read
  synchronously immediately before and after every timed window; the window
  energy is the difference $\Delta E$ (mJ counter, 1 mJ resolution).
- **NVML instantaneous power** `nvmlDeviceGetPowerUsage` sampled by a background
  thread (nominal 50 ms period, ~19 Hz observed); per-window mean, min, max and
  a trapezoidal integral $\int P\,dt$ are recorded as an independent
  cross-check of $\Delta E$.
- **Idle baseline** power: 3 s of power samples before and after each sweep
  (mean reported, not silently subtracted; both gross and idle-subtracted
  energy per bit are reported).
- **Device state**: SM clock, memory clock, temperature and throttle reasons
  are recorded at the end of every window.
- **Board-level caveat**: the NVML reading covers the whole T4 board/module
  (GPU die, GDDR6 memory and voltage regulation); it is **not** a chip-only,
  HBM-only or DRAM-interface-only measurement. It excludes host CPU/DRAM
  energy other than what the GPU board itself spends receiving PCIe traffic.

## P1 — Device-memory streaming across the cache boundary

- Float32 buffers of size $S \in \{1, 2, 4, 8, 16, 32, 64, 128, 256, 512\}$ MiB;
  the timed operation is `torch.sum(buf)` (a streaming read of $S$ bytes)
  repeated $R$ times per window, with $R$ fixed per size from a pilot so that a
  window lasts at least ~0.4 s.
- 3 warm-up reads, then 10 timed windows per size; size order shuffled with a
  fixed seed.
- Metrics: CUDA-event window time, achieved read bandwidth (bytes / time),
  gross energy per bit ($\Delta E$/bytes) and idle-subtracted energy per bit
  ($(\Delta E - P_{\text{idle}} t)$/bytes).
- **Hypothesis H1** (descriptive): buffers within L2 (≤ 4 MiB) show higher
  achieved bandwidth and lower idle-subtracted energy per bit than buffers
  far beyond L2 (≥ 64 MiB).

## P2 — Host→device transfer over PCIe

- $S \in \{4, 16, 64, 256, 512\}$ MiB copied host→device from a **pinned** and
  from a **pageable** host buffer, repeated so each window lasts ≥ ~0.4 s;
  3 warm-ups, 10 timed windows.
- Metrics: achieved copy bandwidth (GB/s), gross and idle-subtracted energy per
  bit; NVML PCIe RX throughput sampled as a sanity check.
- **Hypothesis H2**: the measured gross energy per bit is positive and is
  reported as a board-level PCIe-ingest value; it is compared **descriptively**
  with the published off-chip DRAM I/O (10–20 pJ/bit) and HBM2 (3.9 pJ/bit)
  figures of the analytical context — no equality is claimed.

## P3 — Layered probe across $(R_C, R_B)$ with a fixed policy set

- Workload: the layered matmul program of the accelerator probe — $d = 2048$,
  24 layers, batch size 8, float32, weights drawn once with a fixed seed and
  scaled by $1/\sqrt{d}$; one step is the 24 layer matmuls over the batch-8
  activation.
- **Fixed policies** (chosen before measuring):
  1. `sync_pageable` — offloaded layers copied host→device from pageable host
     memory, then computed; resident layers computed only.
  2. `sync_pinned` — the same with pinned host staging.
  3. `overlap_pinned` — double-buffered: a copy stream prefetches the next
     offloaded layer while the compute stream runs the current layer.
  4. `resident` — the $R_C = 1$ point of sweep A (no copies); all policies
     coincide there.
- **Sweep A (residency)**: resident fraction
  $f \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0\}$ with
  `comp_repeats = 1`; the three offloading policies at $f < 1$, the resident
  point measured once.
- **Sweep B (overlap)**: $f = 0.6$ fixed, `comp_repeats` $\in \{1, 2, 4, 6, 8,
  12, 16, 24\}$; policies `sync_pinned` and `overlap_pinned`.
- **Warm-up and windows**: 3 warm-up steps discarded per (point, policy) after
  allocation; then 10 timed windows. Each window is $k$ consecutive steps with
  $k = \max(1, \lceil 0.4\,\text{s} / t_{\text{step,pilot}}\rceil)$ (capped at
  50), fixed from a 3-step pilot and recorded.
- **Per-window measurands** (all written raw to JSONL):
  - $T_{\text{comp}}$ — an isolated full-step compute pass (all 24 layers
    resident, no transfers), CUDA events;
  - $T_{\text{transfer}}$ — an isolated copy pass of the same offloaded bytes
    with the same staging type, CUDA events;
  - $T_{\text{total}}$ — the end-to-end step time under the policy
    (window event time / $k$ steps), with in-step compute-stream and copy-stream
    events recorded for the overlapped policy;
  - $\Delta E$ (NVML cumulative counter), power samples, clocks, temperature.
- $R_C = f$; $R_B = T_{\text{comp}} / T_{\text{transfer}}$ (per window); labels
  from the released classifier ($\theta_C = 0.5$, $\theta_B = 1$).
- **Predictions**:
  - **H3 (residency)**: mean $T_{\text{total}}$ at capacity-limited points
    ($R_C < 0.5$) exceeds that at $R_C = 1$ for each policy (direction only).
  - **H4 (overlap)**: for `overlap_pinned`, the speed-up over `sync_pinned` is
    compared with the ideal-overlap prediction $1 + \min(R_B, 1/R_B)$; we report
    whether overlap helps and whether it reproduces in both sessions — no pass
    is forced.
  - **H5 (energy)**: step energy and energy per transferred byte fall as $R_C$
    rises; measured $\Delta E$ is compared descriptively with the Eq. (6) floor
    using the published $e_{\text{bit}}$ values (3.9 pJ/bit HBM2 reference;
    10–20 pJ/bit off-chip DRAM).

## Sessions and statistics

- **Two independent sessions** = two separate kernel runs on separate occasions,
  fresh process and CUDA context, same script (SHA-256 recorded in each
  `run_info`), device name and driver recorded.
- Reported statistics: mean ± sample s.d. across the 10 windows per
  point/policy/session; 95 % percentile bootstrap confidence interval of the
  mean (10,000 resamples, fixed seed `20261224`); both per session and pooled
  across sessions (n = 10 windows per session, 2 sessions, 20 windows pooled).
  Window count, session count and CI method are stated with every summary.
- Negative or null outcomes are recorded as measured; no criterion is written to
  prefer one outcome.

## What this does not establish

- Not a chip-only or HBM-only energy measurement; not host-DRAM energy; not a
  production serving stack (vLLM/DeepSpeed/FlexGen); not a real model checkpoint
  (randomly initialised weights, so latency/energy depend on shapes and
  residency, not weight values); one accelerator model (T4) only; no claim of
  hardware-population generalisation.
