# Round-4 GPU measurements (NVIDIA Tesla T4 ×2)

Protocol (committed **before** any Round-4 measurement):
[`paper/submission/gpu_energy_r4_protocol.md`](../../../paper/submission/gpu_energy_r4_protocol.md)
(commit `ead186c13a8d8796e8cc2c27467a36aea5a8414c`).

## Session

- Kernel: `geunsiklim/orion-r4-t4` (private), one session tagged `r4_t4`,
  2026-12-24 02:28:47–02:51:30 UTC (22 min 43 s).
- Probe: `code/experiments/gpu_energy_r4_probe.py`
  SHA-256 `046aa946865b17fc3b694458fcc498ea600cc1d761533a7fa0168bc8e8f3a1b0`
  (identical to `run_info_r4_t4.json:script_sha256`).
- Device: two NVIDIA Tesla T4 boards (16 GB GDDR6 each, 4 MiB L2, 70 W board
  power limit, compute capability 7.5, driver 580.178.04). No HBM2 device; no
  `intel-rapl` host energy domain.
- `records_r4_t4.jsonl` — **416 raw per-window records** (919,746 bytes;
  SHA-256 `ec1ecc8cad7e38f400471a286cbe793b970a04212bfcd9c6a3a8b11f3f8d724b`):
  interconnect 80 (X1), host-vs-package 50 (X2), precision 40 (X3),
  precision-offload 40 (X3), large-prefill 110 (X4), large-decode 40 (X4),
  dvfs-sweep 50 (X5), thermal-soak 6 (X5).
- `run_info_r4_t4.json` — devices, capability (C0), idle baseline per board,
  grids, model revisions, power-limit attempt outputs.
- `summary.json` — analysis output written by `analyze_gpu_energy_r4.py`.
- Checkpoints: `facebook/opt-350m` revision `08ab08cc...` (24 layers, d=1024,
  331 M parameters) and `facebook/opt-1.3b` (24 layers, d=2048, 1,315,758,080
  parameters; revision recorded in `run_info_r4_t4.json`).

## Blocks

- **X1 interconnect**: same-board D2D copy, GPU0→GPU1 copy (peer access
  reported true), pinned host↔device copies; 64 and 512 MiB; both boards
  metered for the cross-board copy.
- **X2 host DRAM vs second package**: OPT-350M forward (T=512): resident,
  host pageable sync, host pinned sync, host pinned overlap, dual-GPU 12/12
  shard (boundary activation crosses only).
- **X3 precision scaling**: OPT-350M resident fp32 / fp16 / bf16 / weight-only
  int8 (per-output-channel symmetric int8 storage, fp32 arithmetic), plus
  offloaded f=0.5 fp32 vs fp16 (sync and overlap pinned).
- **X4 larger checkpoint in two phases**: OPT-1.3B prefill (512 tokens;
  resident fp32, f∈{0,0.25,0.5,0.75} sync/overlap, fp16 f=0.5) and decode
  (64 single-token steps after a 512-token prefill; resident, sync f=0.5,
  overlap f=0.5, sync f=0.75).
- **X5 board power envelope**: power-limit / clock-lock attempts, load-intensity
  sweep (T∈{64,128,256,512,1024}), 60 s thermal soak (6 × 10 s blocks).
- **X6 analytical design map**: computed in the analysis script from measured
  T4 links + datasheet constants in `code/results/hardware_context/hardware_tiers.json`.

## Headline observations (all from the committed records)

- **Power limit not modifiable** in the container: `nvidia-smi -pl 40/50`
  answered "not a valid power limit which should be between 60.00 W and
  70.00 W", `-pl 60` and `--lock-gpu-clocks` answered "Insufficient
  Permissions", NVML `nvmlDeviceSetPowerManagementLimit` raised
  `NVMLError_NoPermission`. Limit stayed 70 W; no power-cap sweep is reported.
- **X1 (512 MiB)**: GPU0→GPU1 copy 9.9 GB/s, 54.3 ms/copy, 942.6 pJ/bit gross
  (board 0 515.2, board 1 427.4; idle-subtracted 152.1); pinned host→GPU
  12.3 GB/s, 410.4 pJ/bit gross (71.1 idle-subtracted); GPU→host 13.1 GB/s,
  399.1 pJ/bit; same-board D2D 116.8 GB/s, 68.7 pJ/bit.
- **X2 OPT-350M (T=512, logits exact 0 in every window)**: isolated step
  latency resident 108.7 ms; host pageable 206.1 ms (R_B 0.83), host pinned
  sync 136.5 ms (R_B 2.39), host pinned overlap 113.5 ms (R_B 2.22);
  dual-package shard 83.7 ms (throughput 77.4 ms; R_B ≈ 215 for the activation
  transfer). Shard moved 4.2 MB per step against 604.6 MB of weights (144×).
  Step energy: resident 7.37 J, host sync 9.22 J, host overlap 7.81 J,
  dual shard 9.79 J (both boards; idle-subtracted 4.95 vs 4.41 vs 3.72 J).
  The shard was 0.61× the latency of synchronous pinned host staging and 0.77×
  resident latency, but 1.06× host-staged and 1.33× resident energy: the
  energy-saving part of hypothesis X2-H1 did not hold. Shard boards drew
  60.9 + 56.1 W = 123 W and the throttle register was zero in 8/10 windows
  (resident: non-zero 8/10; host sync: 10/10).
- **X3 precision (OPT-350M, T=512)**: decoder weight bytes 1209 MB (fp32),
  605 MB (fp16, bf16), 304 MB (int8). fp32 112.0 ms / 0.0147 J per token;
  fp16 21.7 ms / 0.0028 J (max |Δlogit| 0.0316, KL 7.7e-6, top-1 agrees);
  bf16 167.0 ms / 0.0208 J (max |Δ| 0.122); int8 139.9 ms / 0.0180 J
  (max |Δ| 0.457, KL 1.8e-3). Effective residency at a fixed 512 MiB budget:
  0.44 → 0.89 → 1.00. Offloaded f=0.5: fp32 R_B 2.20, fp16 R_B 0.62–0.64
  (step time 0.28×, energy 0.27×).
- **X4 OPT-1.3B**: prefill resident 445.6 ms (0.87 ms / 0.057 J per token);
  sync pinned cap-limited mean 617.8 ms (1.39× resident; R_B 1.00 at f=0 to
  4.16 at f=0.75); overlap f=0.5 419.4 ms (1.29× faster than sync; logits
  exact). Decode resident 22.3 ms / 1.452 J per token (25.6× slower and 25.5×
  more energy per token than prefill); offloaded decode R_B 0.12–0.24 (all
  < 1), sync f=0.5 218.5 ms (9.8× resident), overlap f=0.5 197.3 ms (1.11×),
  sync f=0.75 120.2 ms (5.4×); logits exact at decode step 64 (fp16 against
  fp16 resident). Protocol gaps recorded: no timed fp16 resident prefill point;
  no decode point below θ_C = 0.5.
- **X5 DVFS/thermal**: throttle register non-zero in every sweep and soak
  window; window-mean SM clock 730–918 MHz, power 62.3–67.7 W, temperature
  75–80 °C; energy per token 0.0141–0.0213 J (1.51× across the sweep).
  Soak: step time 114.0 → 116.3 ms, clock 807 → 774 MHz, temperature 75.3 →
  76.8 °C, energy per token 0.0147 → 0.0151 J.
- **X6 design map (datasheet projection)**: a 70B fp16 model on an 80 GB H100
  leaves 60 GB non-resident; hiding it needs 827.8 GB/s in prefill (T=512,
  NVLink-class) but 423,857 GB/s in decode, far above HBM3e (4,800 GB/s).
  On a 16 GB T4: 112.4 GB/s prefill, 57,571 GB/s decode, against the measured
  12.3 GB/s pinned host copy and 9.9 GB/s board-to-board copy.

## Analysis

```
python code/experiments/analyze_gpu_energy_r4.py
python code/experiments/export_paper_results.py
```

writes `summary.json`, `paper/generated_gpu_energy_r4.tex` (main-text macros),
the seven Round-4 SI tables (`paper/generated_gpu_energy_r4_*_table.tex`,
Supplementary Tables 9–15) and the updated Table 2 rows
(`paper/generated_accel_table.tex`). `code/tests/test_analyze_gpu_energy_r4.py`
checks the script hash, that the committed summary equals a fresh analysis,
exact logits, both-board metering, the honest energy and capability outcomes
and the design-map labelling.
