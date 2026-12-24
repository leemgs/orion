# Round-5 measurements (NVIDIA Tesla T4 ×2 host CPU + GPU)

Protocol (committed **before** any Round-5 measurement; two pre-measurement
amendments in the same file):
[`paper/submission/gpu_energy_r5_protocol.md`](../../../paper/submission/gpu_energy_r5_protocol.md)
(original commit `6b94da8bc34a4899f801ac9739b2e2da52372dce`, amendment commits
`4d03654`, `af6d8cf`, `d8a28c5`). The sentence-by-sentence audit of the Round-4
review that motivated the session is
[`paper/submission/gpu_energy_r5_significance_audit.md`](../../../paper/submission/gpu_energy_r5_significance_audit.md).

## Session

- Kernel: `geunsiklim/orion-r5-t4` (private), one session tagged `r5_t4`,
  2026-12-24 03:39:03–04:15:25 UTC (36 min 22 s).
- Probe: `code/experiments/gpu_energy_r5_probe.py`
  SHA-256 `178156ac5f51405fc6598bc60ead2f4051619e6ea5ef50f3fe9cf2ad7cf7ee71`
  (identical to `run_info_r5_t4.json:script_sha256`).
- Device: two NVIDIA Tesla T4 boards (16 GB GDDR6 each, 4 MiB L2, 70 W board
  power limit, CC 7.5, driver 580.178.04) and the host x86 CPU
  (Intel Xeon at 2.00 GHz, 4 logical CPUs, 39 MiB L3, 31 GB RAM, torch default
  2 threads). No host RAPL energy file (`intel-rapl` domains absent), so no CPU
  energy is reported. Power limit not modifiable (`nvidia-smi -pl 60` exit 4,
  NVML `NVMLError_NoPermission`), recorded verbatim.
- `records_r5_t4.jsonl` — **516 raw per-window records** (1,080,939 bytes;
  SHA-256 `12d76e4c7145b2defea3cbdfb62c60ed2eb16f68755d34aa10409c977026b8ea`):
  cpu_mem_bw 80 (Y1), cpu_infer 30 (Y1), scale_prefill 60 (Y2), scale_decode 60
  (Y2), gap_fp16_prefill 10 (Y3a), gap_decode 70 (Y3b), idle_power 6 (Y4c),
  batch_sweep 120 (Y4a), kv_sweep 80 (Y4b).
- `run_info_r5_t4.json` — devices, host CPU/RAM/cache, capability, idle
  baseline per board, grids, checkbox revisions, power-limit attempts
  (SHA-256 `63801fd2add35669a79df5f7597d024d515b2e0bf7c30a0f360d3b7dc1ef57e4`).
- `summary.json` — analysis output written by `analyze_gpu_energy_r5.py`
  (SHA-256 `1a6930522df665db00c8aeacb4d9c90bb8329dc783e91d5f67487063dc7e960f`).
- Checkpoints: `facebook/opt-350m` (24 layers, d=1024, 331 M parameters),
  `facebook/opt-1.3b` (1,315,758,080 parameters), `facebook/opt-2.7b`
  (2,651,596,800 parameters, 32 layers, d=2560) and `facebook/opt-6.7b`
  (6,658,473,984 parameters, 32 layers, d=4096) — revisions recorded
  in `run_info_r5_t4.json`.

## Blocks

- **Y1 host processor (second architecture)**: numpy copy/triad on
  1/8/64/512 MiB (10 windows each); OPT-350M fp32 on the CPU, prefill over
  512 tokens at 1 and at the default 2 threads, decode 32 tokens; host RAPL
  absent (CPU energy not reported).
- **Y2 industrial-scale checkpoints (fp16 on one T4)**: `facebook/opt-2.7b`
  and `facebook/opt-6.7b` resident prefill ($T=512$) and decode (pilot-calibrated
  window), plus host-pinned `sync_pinned` / `overlap_pinned` at $f=0.5$
  (16 of 32 layers). Peak allocated 5.34 GB / 13.35 GB. The X6 projection
  formula is evaluated for the 6.66 B checkpoint (projection errors reported).
- **Y3 Round-4 protocol gaps**: OPT-1.3B fp16 resident prefill timing point;
  fp32 decode grid `sync_pinned` f∈{0,0.25,0.5,0.75} and `overlap_pinned`
  f∈{0.25,0.5} (capacity-limited points exist in decode).
- **Y4 batch, KV cache and idle power**: OPT-350M fp32 prefill at
  B∈{1,2,4,8} (resident, sync/overlap f=0.5); decode at batch 1 with prompt
  length S∈{128,512,1024,2048}; per-board idle blocks (3 × 10 s after 20 s
  settle) giving $P_{\mathrm{idle}}$ used in the crossover law on the Round-4
  X2 records.
- **Y5 energy-versus-bandwidth-density boundary** (analysis only): measured
  links + literature/datasheet constants from `hardware_tiers.json`, labelled
  separately (no device/circuit/silicon was fabricated).

## Amendments (recorded before measurement)

1. Y2b candidate order: `facebook/opt-6.7b` primary (13.7 GB fp16, fits one
   16 GB board with working shells), `Qwen/Qwen2.5-7B` fallback (15.2 GB fp16
   leaves under 1 GiB on a T4).
2. Decode windows of Y2, Y3b, Y4b use a pilot-calibrated step count
   $D=\mathrm{clamp}(\lceil 2.0\,\mathrm{s}/t_{\mathrm{token}}\rceil,16,128)$
   (smoke runs returned zero or quantized NVML counter increments on 45–60 ms
   windows; smoke runs are never used as data).

## TPU attempt

A separate capability kernel `geunsiklim/orion-r5-tpu-cap`
(`enable_tpu: true`, `machine_shape: TpuV5E8`, private) was submitted at
2026-12-24 03:22 UTC; it remained `QUEUED` without allocation through the end
of the session (more than an hour) and returned no data. No TPU measurement
exists.

## Headline observations (all from the committed records)

- Host DRAM copy 10.8 GB/s at 512 MiB (24.9 GB/s at 8 MiB, L3); OPT-350M CPU
  prefill 1870.5 ms (0.6 GB/s achieved) and decode 151.7 ms/token (8.0 GB/s,
  74% of host DRAM copy). CPU energy not measurable (no host RAPL).
- OPT-6.7B fp16 resident prefill 423.1 ms (0.83 ms/token, 0.054 J/token);
  decode 189.5 ms/token, 11.28 J/token; half host-pinned prefill 832.7 ms at
  $R_B=0.76$; decode 600.8 ms. OPT-2.7B: prefill 175.6 ms, decode 68.4 ms/token,
  offloaded prefill 304.0 ms at $R_B=0.72$.
- X6 projection error at 6.66 B: compute −75%, transfer −5%, R_B −74%
  (projected 0.20 vs measured 0.76); corrected 70B H100 threshold 209 GB/s
  prefill and 106,758 GB/s decode (corrected projection, still ≫ HBM3e).
- OPT-1.3B fp16 resident prefill 89.7 ms (0.011 J/token); decode capacity-limited
  points average 16.1× resident (functioning residency criterion in decode);
  overlap recovery 1.07–1.10×.
- Batch B=1→8 lifts $R_B$ 2.63→16.91 (transfer constant, spread 1.0007);
  KV-cache growth S=128→2048 (25→403 MB/step) leaves step time unchanged
  (1.004×).
- Idle power 32.4 W per board; with the law $E_k=kP_{\mathrm{idle}}T_k+E_{\mathrm{dyn},k}$,
  the dual shard needs $s^*=2.34$ speed-up vs measured 1.30 (predicted
  $E_2/E_1$ within −5.3%).
- Energy boundary: measured host pinned 71.1/410 pJ/bit (idle-subtracted/gross)
  vs literature HBM2 3.9 pJ/bit (18–105×); one 14 GB fp16 7B pass: HBM2 0.44 J,
  host pinned 8.0–46 J, board-to-board 17–106 J.

## Open issues

- No HBM2 device, no TPU data, no host CPU energy, board-level NVML only.
- No measured model above 6.66 B parameters (70 B remains a projection).
- No device, circuit, silicon or interposer was fabricated.
