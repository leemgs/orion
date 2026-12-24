# Round-3 GPU measurements (NVIDIA Tesla T4 ×2)

Protocol (committed **before** any Round-3 measurement):
[`paper/submission/gpu_energy_r3_protocol.md`](../../../paper/submission/gpu_energy_r3_protocol.md).

## What was requested and what the runtime provided

The protocol asked the Kaggle free GPU runtime for an NVIDIA Tesla P100
(16 GB HBM2) through `machine_shape: NvidiaTeslaP100`. The Kaggle CLI answered:

```
⚠ Warning: 'NvidiaTeslaP100' is retired.
  Sessions run on the default GPU (NvidiaTeslaT4) instead.
```

The dedicated capability kernel (`geunsiklim/orion-r3-capability`, pushed with
`NvidiaTeslaP100`) and the measurement kernel both recorded **two NVIDIA Tesla
T4 boards** (16 GB GDDR6 each, 4 MiB L2, 70 W power limit, compute capability
7.5, driver 580.178.04, PyTorch 2.11.0+cu130, Python 3.13.16). No HBM2 device
was measured; the T4×2 multi-board topology and float16/float32 sensitivity
were the preregistered fallback. Host `intel-rapl` domains were absent from the
container (`/sys/class/powercap/intel-rapl*` did not exist), so no host
CPU/DRAM energy is reported.

## Session

- Kernel: `geunsiklim/orion-r3-t4` (private), one session tagged `r3_t4`,
  2026-12-24 00:38:06–01:02:23 UTC (24 min 17 s), same script hash in the
  embedded notebook and in `run_info_r3_t4.json`.
- Probe: `code/experiments/gpu_energy_r3_probe.py`
  SHA-256 `3f6a7ac49634087c69382f71e64cd48ec324420c1b80b3dcf40a62746eb2d4ec`
  (identical to `run_info_r3_t4.json:script_sha256`).
- `records_r3_t4.jsonl` — 1,020 raw per-window records (1,509,648 bytes;
  SHA-256 `df3a888a001b906177aed89f0303d384ca3fae966b8f3882f0c89d90130471cb`):
  100 streaming (`P1`), 20 float16/float32 streaming (`P1b`), 100 H2D (`P2`),
  440 layered (`P3`), 40 concurrent two-board streaming (`G1`), 320 real
  checkpoint (`M1`: 31 points × 10 windows + 10 `accelerate_auto` windows).
- `run_info_r3_t4.json` — device, driver, capability check (C0), RAPL status,
  topology/idle, model revision, grid and the accelerate device map.

## Blocks

- **P1/P2/P3**: identical grids to `paper/submission/gpu_energy_protocol.md`.
- **P1b**: 512 MiB float32 vs float16 streaming.
- **G1**: device count, PCIe link generation/width per board, per-board idle and
  concurrent streaming of 4 MiB and 512 MiB buffers on both boards.
- **M1**: `facebook/opt-350m` (revision `08ab08cc4b72ff5593870b5d527cf4230323703c`,
  24 decoder layers, d=1024, 331 M parameters; checkpoint stored in float16 and
  cast to float32 for the run), full decoder forward over $L$ tokens, batch 1.
  Policies: resident, `sync_pageable`, `sync_pinned`, `overlap_pinned`
  (double-buffered copy stream), and an existing-stack reference
  `accelerate_auto` (`device_map="auto"`, `max_memory={0: "300MiB", "cpu": "12GiB"}`).
  Each window records logits compared with the resident forward (last-position
  max absolute difference; tolerance 1e-3).
- Energy: NVML cumulative counter (`nvmlDeviceGetTotalEnergyConsumption`, mJ)
  around every window; `power.draw` and NVML PCIe RX/TX sampled at ~50 ms;
  CUDA-event timestamps; SM/memory clocks, temperature and throttle reasons.

## Headline observations (all from the committed records)

- Trapz `power.draw` integral vs cumulative counter: median 100.4 % (5–95th
  percentile 93.0–107.0 %, n=1,020 windows).
- NVML PCIe RX counter during pinned 512 MiB copies: 12.4 GB/s vs 12.4 GB/s
  measured (100 %); Pearson r = 1.00 across P2 windows.
- Idle mean power across session (before/mid/after) and per-board checks:
  28.0–43.2 W.
- P1b: float32 276.7 GB/s / 30.0 pJ/bit vs float16 274.9 GB/s / 30.0 pJ/bit.
- G1 concurrent: 512 MiB 276.7 GB/s / 29.5 pJ/bit on board 0 vs 277.1 GB/s /
  30.4 pJ/bit alone; 4 MiB 286.0 GB/s / 28.2 pJ/bit vs 347.4 GB/s / 21.4 pJ/bit
  alone (the small L2-resident buffer is affected by running both boards).
- P3 synthetic re-run (n=10): resident 2.84 ms / 0.188 J; $R_C=0$ sync_pinned
  34.7 ms / 1.85 J; capacity-limited ratios 25.1× pageable, 9.9× sync pinned,
  9.2× overlap; additive error max 7.2 % (pinned 0.5 %); floor 25.8–132×.
  Agreement with Round-2 session 1: median 0.2 %, max 22.9 % (largest at the
  ~2–3 ms fully resident point).
- M1 OPT-350M, $L=512$: resident 141.8 ms / 9.56 J; $R_C=0$ sync_pinned 176.5 ms /
  11.54 J; overlap 139.8 ms / 9.20 J; pageable 333.1 ms / 21.17 J; accelerate
  auto placed 2/24 layers on the GPU ($R_C=0.08$) at 356.7 ms / 21.9 J. Logits
  matched the resident forward exactly (max abs diff 0 for all 32 points).
  Additive prediction error mean 14.8 %, max 22.1 %. Overlap speed-up
  1.03–1.27× against ideal 1.09–1.77×; attainment 44–76 % for $R_B<1$.
  Movement increment above the pooled resident baseline is positive at 17/24
  offloaded points and above the 20 pJ/bit Eq. (6) floor at 16/24 (all 14
  synchronous points hold, 1.5–316×); 7 overlap points have negative increments
  (−1.7 to −0.04 J) because transfer energy is not resolvable above the
  6 % point-to-point variation of the resident reference under the 70 W board
  power cap. SM clock ranged 570–1590 MHz (median 1,410) and the throttle-reason
  register was non-zero in 88 % of M1 windows (temperature 75–81 °C).

## Analysis

```
python code/experiments/analyze_gpu_energy_r3.py
python code/experiments/export_paper_results.py
```

writes `summary.json`, `paper/generated_gpu_energy_r3.tex` and Supplementary
Tables 6–8 (`paper/generated_gpu_energy_r3_{device,model,transfer}_table.tex`).
`code/tests/test_analyze_gpu_energy_r3.py` checks the script hash, that the
committed summary equals a fresh analysis, that all real-model logits match,
and that the unavailable P100 and absent RAPL are recorded as such.
