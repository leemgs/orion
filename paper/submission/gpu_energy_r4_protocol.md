# Round-4 measurements: interconnect and multi-package economics, precision
# scaling, a larger checkpoint in prefill and decode, and board DVFS —
# preregistered protocol

- **Registered**: 2026-12-24 (Asia/Seoul), committed to the repository **before**
  any Round-4 measurement was collected. The commit history (this protocol
  commit before the measurement commit) is the registration record, as for
  `disk_tier_protocol.md`, `gpu_energy_protocol.md` and
  `gpu_energy_r3_protocol.md`.
- **Context**: the Round-3 Nature Electronics review kept *Significance & Broad
  Electronics Interest* at 3.0 because the evidence remained a measurement
  methodology plus analytical/measured background, with no device, circuit,
  packaging or silicon result, no industrial-scale validation and no second
  architecture. A CPU, a disk and a PCIe-attached board cannot be fabricated
  here; this round therefore measures, on the same Kaggle Tesla T4 ×2 runtime
  (no new hardware exists in the environment), the **electronics design levers
  that a packaging/interconnect engineer actually chooses**: a second package
  and the board-to-board interconnect, weight bit-width (precision scaling), a
  larger released checkpoint in its two workload phases (prefill and
  autoregressive decode), and the board's DVFS/thermal power envelope. An
  analytical design map built from the measured coefficients and published
  datasheet constants is labelled as a projection, never as a measurement.
- **Ethics**: every value written is measured on the device. No fabricated or
  modelled values; failed blocks, permission walls, unsupported datatypes and
  negative results are recorded as measured. `machine_shape` stays
  `NvidiaTeslaT4`; no portal login or submission is performed.
- **Hardware**: the same Kaggle Tesla T4 ×2 runtime as Round 3 (16 GB GDDR6 per
  board, 4 MiB L2, 70 W board limit, CC 7.5). Device identity, driver, clocks,
  power limit and peer-access support are recorded verbatim in
  `run_info_r4_t4.json`.

## C0 — Environment capability check (no scientific data)

Recorded before any timed block: per-device name, memory, L2, compute
capability, NVML driver version, power limit, PCIe current/maximum link
generation and width; `torch.cuda.can_device_access_peer(0, 1)` and the peer
copy path actually used; support probes for NVML cumulative energy and PCIe
throughput; host RAPL existence (expected absent, recorded); `transformers`,
`accelerate`, `huggingface_hub`, `bitsandbytes` availability and
`huggingface.co` reachability; and the exact outcome of attempting to change
the board power limit (`nvidia-smi -pl 40`, `-pl 50`, `-pl 60`, and the NVML
`nvmlDeviceSetPowerManagementLimit` call) and of `nvidia-smi --lock-gpu-clocks`.

## X1 — Interconnect microbenchmark (GPU–GPU peer copy vs host copies)

Fixed grid, ×2 boards, 512 MiB and 64 MiB buffers (float32):

| tag | transfer |
|---|---|
| `d2d_same` | device 0 → device 0 copy (same-board reference) |
| `d2d_peer` | device 0 → device 1 copy (`dst.copy_(src)`; peer copy if peer access is available, otherwise the CUDA peer path over PCIe) |
| `h2d_pinned` | host pinned → device 0 copy (same-session PCIe reference) |
| `d2h_pinned` | device 0 → host pinned copy |

3 warm-up copies, 10 timed windows per point (window ≈1 s, pilot-calibrated
repeats). Metrics: achieved bandwidth (bytes × repeats / CUDA-event window
time), latency per copy, board-0 and board-1 NVML cumulative-energy
differences, energy per bit for each board and the two-board sum, PCIe RX/TX
throughput samples on both boards, SM/memory clocks, temperature. Peer access
being unavailable is a recorded result, not a reason to skip the block.

## X2 — Host-DRAM offloading vs a second package on a released checkpoint

Checkpoint `facebook/opt-350m` (weights fp32 on the device, 24 decoder layers,
$d=1024$, hidden $T=512$ tokens, batch 1; embedding and output head resident on
board 0 in every policy and excluded from the residency count). Policies (all
measured with 3 warm-up steps and 10 timed windows, window ≈1 s, ≤200 steps):

1. `resident` — 24 layers on board 0.
2. `host_sync_pageable` — 12 layers (layers 0–11) copied from pageable host
   memory before computing each layer.
3. `host_sync_pinned` — the same from pinned host memory.
4. `host_overlap_pinned` — double-buffered pinned prefetch.
5. `dual_gpu_shard` — 12 layers resident on board 0 and 12 layers resident on
   board 1; only the hidden-state activation (and the attention mask) crosses
   between boards at the layer boundary and the final hidden state returns to
   board 0 for the output head. Weights are never moved.

Per window: $T_{\mathrm{comp}}$ (isolated resident forward), $T_{\mathrm{transfer}}$
(isolated copy of the 12 offloaded layers' parameters; for `dual_gpu_shard`,
isolated copy of the boundary activation tensor of the same batch and
sequence), $T_{\mathrm{total}}$, step energy (board-0 counter; for
`dual_gpu_shard` the sum of both boards' counters, reported per board too),
$R_C = n_{\mathrm{resident}}/24$, $R_B = T_{\mathrm{comp}}/T_{\mathrm{transfer}}$,
bytes moved per step (weights for host policies, activations for the shard
policy), and the last-position logits versus the resident reference (a point is
valid only if max abs diff ≤ 1e-3; invalid points are reported as invalid).

- **X2-H1 (package vs host DRAM)**: at the same layer split (12/12), the
  dual-package shard has lower mean step latency and lower step energy than
  `host_sync_pinned`, because per-step cross-package traffic is the activation
  tensor rather than the offloaded weights; report the measured ratios.
- **X2-H2 (cost of splitting)**: `dual_gpu_shard` step latency is compared with
  `resident`; the direction is reported without forcing a pass.
- **X2-H3 (traffic compression)**: report the ratio of weight bytes to
  activation bytes moved per step and the measured per-bit energy of each link.

## X3 — Precision scaling (weight bit-width as a capacity/bandwidth lever)

Checkpoint `facebook/opt-350m`, hidden $T=512$, batch 1, 10 windows per point.
Resident modes:

1. `fp32` (reference), 2. `fp16`, 3. `bf16` (attempted; if the device or
   PyTorch rejects it, the exact error is recorded and no value is reported),
   4. `int8_wo` — weight-only int8 storage: every `nn.Linear` weight of the 24
   decoder layers is symmetrically quantized per output channel to int8 with an
   fp32 scale, stored as int8 on the device, and dequantized to fp32 at use
   (arithmetic remains fp32; this is a storage-format measurement, not an
   integer-kernel result).

For every mode: decoder weight bytes, peak device memory allocated, $T_{\mathrm{step}}$,
$E_{\mathrm{step}}$, energy per token, and the logits versus the fp32 resident
reference (max abs diff, mean abs diff, top-1 token agreement, and the mean KL
divergence of the softmax over the last position).

Offloaded precision check at $f=0.5$ (12 layers offloaded), `sync_pinned` and
`overlap_pinned`, in `fp32` and `fp16` (pinned fp16 host states, fp16 working
shells): report $R_B = T_{\mathrm{comp}}/T_{\mathrm{transfer}}$, $T_{\mathrm{step}}$,
$E_{\mathrm{step}}$ and the effective residency at a **fixed 512 MiB fast-memory
budget**, $R_C^{\mathrm{eff}} = \min(1, 512\,\mathrm{MiB}/W_{\mathrm{model}})$,
computed from the measured weight bytes (analytical mapping of a measured byte
count; labelled as such).

- **X3-H1**: halving the stored weight width halves the bytes transferred per
  step and increases $R_C^{\mathrm{eff}}$ at the fixed budget; report measured
  values and any deviation.
- **X3-H2**: report the measured logit/log-probability change for each format
  relative to fp32 (no accuracy threshold is forced; the values are reported as
  measured).

## X4 — Larger released checkpoint in two workload phases (prefill and decode)

Primary checkpoint `facebook/opt-1.3b` (24 decoder layers, $d=2048$, 32 heads,
released weights; revision hash recorded). Preregistered fallback if download
or load fails: `gpt2-large` (36 blocks, $d=1280$); the reason for any fallback
is recorded. Weights fp32 unless stated; `torch.no_grad()`.

**Prefill phase** (one forward over $T=512$ tokens, batch 1):

- resident `fp32` and `fp16`;
- residency sweep $f \in \{0, 0.25, 0.5, 0.75\}$ with `sync_pinned` and
  `overlap_pinned` (fp32), with resident `fp32` at $T=512$ as the incremental
  baseline;
- precision check at $f=0.5$: `fp16` `sync_pinned` and `overlap_pinned`.

**Decode phase** (autoregressive, one token per step with the KV cache):

- prefill 512 tokens with `use_cache=True`, then measure 64 consecutive decode
  steps (each step feeds the next token and updates the cache);
- resident `fp32` and `fp16`; offloaded `fp32` at $f=0.5$ `sync_pinned`,
  $f=0.5$ `overlap_pinned` and $f=0.75$ `sync_pinned`;
- per decode step: $T_{\mathrm{decode}}$, $E_{\mathrm{decode}}$, bytes of
  offloaded weights moved per token, $R_B = T_{\mathrm{comp,decode}}/T_{\mathrm{transfer,decode}}$
  (with $T_{\mathrm{comp,decode}}$ the isolated resident one-token step and
  $T_{\mathrm{transfer,decode}}$ the isolated copy of the offloaded layers), and
  the next-token logits versus the resident reference at the same step (max
  abs diff; valid ≤1e-3 against the same-precision resident).

- **X4-H1 (phase contrast)**: resident decode latency and energy per token
  exceed resident prefill latency and energy per token at the same checkpoint.
- **X4-H2 (residency direction)**: for `sync_pinned`, mean latency at
  capacity-limited points ($f<0.5$) exceeds full residency in both phases.
- **X4-H3 (phase in $R_B$)**: decode offloaded points have $R_B<1$ (transfer
  exposes the step), while prefill points span a wider $R_B$; report the
  measured values.

## X5 — Board power envelope (DVFS and thermal behaviour)

- **X5a power limit**: attempt `nvidia-smi -pl 40/50/60` and
  `nvmlDeviceSetPowerManagementLimit`; record stdout/stderr and read back the
  limit. If a change succeeds, run the fixed workload (OPT-350M resident fp32,
  $T=512$) at each achieved limit (10 windows); if it is denied, record the
  exact message and do not report a power-cap sweep.
- **X5b load-intensity sweep** (always measured): OPT-350M resident fp32
  forward at $T \in \{64, 128, 256, 512, 1024\}$, batch 1, 10 windows per
  point; per window record mean power, SM clock, memory clock, temperature,
  throttle-reason bitmask, $T_{\mathrm{step}}$ and energy per token.
- **X5c thermal soak** (always measured): 60 s of continuous OPT-350M resident
  fp32 forward ($T=512$) on board 0; the background sampler records power, SM
  clock, temperature, throttle reasons and cumulative energy every 0.5 s
  (experiment `thermal_soak`); per 10 s block the energy per token and mean
  clock are reported.

- **X5-H1**: report the measured spread of energy per token across clock and
  temperature states (DVFS/thermal variation) and the range of SM clocks and
  temperatures; the magnitude of any time drift during the soak is reported,
  not smoothed.
- **X5-H2**: report whether the board power limit was modifiable (no pass
  forced).

## X6 — Analytical design map (computed in the analysis script; no GPU)

Computed only from the committed Round-4 measured coefficients and the
datasheet/publication constants already in
`code/results/hardware_context/hardware_tiers.json` (NVIDIA H100 SXM, H200
SXM, AMD MI300X, Jetson AGX Orin 64 GB capacities and bandwidths; Horowitz
2014 on-die SRAM 0.16–1.6 pJ/bit and off-chip DRAM I/O 10–20 pJ/bit;
O'Connor 2017 HBM2 3.9 pJ/bit) plus the measured T4 links. Every column is
labelled **measured** (T4 coefficients) or **datasheet projection**.

- Model sizes (weights only, fp16 = 2 bytes/parameter): 0.35, 1.3, 7 and 70
  billion parameters (the 0.35 and 1.3 sizes are the Round-3/Round-4 measured
  checkpoints; the 7 and 70 sizes are the industrial scales of the
  manuscript).
- Fast-package capacities: T4 16 GB (measured device), H100 80 GB, H200 141 GB
  (datasheet). Non-resident bytes $D = \max(0, W - C_{\mathrm{fast}})$.
- Compute times from the datasheet dense fp16 tensor throughput (T4: measured
  resident forward is reported beside the datasheet projection; H100/H200
  989 TFLOPS): prefill $T=512$ tokens, $T_{\mathrm{comp}} = 2NT/F$; decode
  $T=1$, $T_{\mathrm{comp}} = 2N/F$.
- **Required link bandwidth** for $R_B=1$: $B^* = D / T_{\mathrm{comp}}$, compared
  with the measured pinned host link (Round-3 and Round-4 X1) and the datasheet
  HBM3/HBM3e bandwidths; also compared with the dense fp16 ridge.
- **Required energy per bit** for energy parity with arithmetic:
  $e_{\mathrm{bit}}^{*} = N_{\mathrm{ops}}\,e_{\mathrm{op}} / (8D)$ using
  Horowitz's 0.1–0.9 pJ per 32-bit operation bounds, compared with on-die SRAM,
  HBM2 and off-chip DRAM values.
- Output: `paper/generated_gpu_energy_r4_map_table.tex` (SI table) and
  `paper/generated_gpu_energy_r4_links_table.tex` (measured link summary).

## Sessions and statistics

- One fresh kernel run (`r4_t4`), script `code/experiments/gpu_energy_r4_probe.py`;
  its SHA-256, device, driver, checkpoint revisions and grids are recorded in
  `run_info_r4_t4.json`.
- Per-window raw JSONL for every block; 95 % percentile bootstrap confidence
  interval (10,000 resamples, seed 20261224) over windows per point; mean ±
  sample s.d. with $n$ and session tag. Warm-up steps are discarded; pilot
  calibration chooses repeats so each window is ≈1 s.
- Negative or null outcomes (permission walls, unsupported dtype, peer access
  unavailable, direction failures) are recorded as measured.

## Analysis outputs

`code/experiments/analyze_gpu_energy_r4.py` reads the committed raw records
only and writes `code/results/gpu_energy_r4/summary.json`, the main-text
macros `paper/generated_gpu_energy_r4.tex`, and the SI tables
`paper/generated_gpu_energy_r4_interconnect_table.tex`,
`paper/generated_gpu_energy_r4_precision_table.tex`,
`paper/generated_gpu_energy_r4_large_model_table.tex`,
`paper/generated_gpu_energy_r4_dvfs_table.tex`,
`paper/generated_gpu_energy_r4_links_table.tex` and
`paper/generated_gpu_energy_r4_map_table.tex`.

## What this does not establish

- No device, circuit, silicon or interposer was fabricated; the second package
  is a second T4 board over PCIe, **not** an on-package HBM/NVLink/CXL link.
  The X6 design map is an analytical projection from datasheet constants and
  measured T4 coefficients, not a measurement of those technologies.
- Board-level NVML energy only; host CPU/DRAM energy remains unmeasured (no
  RAPL domains); no chip-only or GDDR6-interface energy decomposition.
- One architecture family (Tesla T4, GDDR6), one GPU-to-GPU topology
  (PCIe root complex), released checkpoints of 0.35 and 1.3 billion parameters,
  batch 1, fp32/fp16/weight-only int8; no production serving stack, no
  integer tensor-core kernel, no multi-node fabric.
- The power limit may be non-modifiable in the container; if so, the DVFS
  observation is a passive load-intensity sweep and a thermal soak, not a
  controlled power-cap sweep.
