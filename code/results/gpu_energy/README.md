# GPU energy telemetry and fixed-policy comparison — measured records

Preregistered protocol: `paper/submission/gpu_energy_protocol.md` (committed at
`5e28550`, before any measurement). Probe: `code/experiments/gpu_energy_probe.py`
(SHA-256 `8704f00b…`, recorded in both run logs). Analysis:
`code/experiments/analyze_gpu_energy.py` → `summary.json` and the LaTeX macros
`paper/generated_gpu_energy*.tex`.

## Files

| File | Contents |
|------|----------|
| `records_session1.jsonl` | 640 raw per-window records, session 1 (2026-12-23 22:39:50–22:52:19 UTC) |
| `records_session2.jsonl` | 640 raw per-window records, session 2 (2026-12-23 22:53:18–23:05:43 UTC) |
| `run_info_session1.json`, `run_info_session2.json` | device, driver 580.178.04, script SHA-256, idle baselines, grid |
| `summary.json` | pooled summaries (n = 10 windows/session, 2 sessions, n = 20 pooled) with 95% bootstrap CIs and H1–H5 checks |

Each record is one timed window on an NVIDIA Tesla T4 (16 GB, 4 MiB L2, 70 W
board limit, Kaggle free GPU runtime) and carries the NVML cumulative-energy
counter difference (`energy_counter_j`, mJ counter), the trapezoidal
`power.draw` cross-check (`energy_trapz_j`), raw power samples, SM/memory
clocks, temperature, and CUDA-event timings.

## Blocks (fixed by the protocol)

- **P1 stream** (100 windows/session): `torch.sum` over float32 buffers of
  1–512 MiB; achieved bandwidth and gross / idle-subtracted energy per bit.
- **P2 h2d** (100 windows/session): pinned and pageable host→device copies of
  4–512 MiB.
- **P3 layered** (440 windows/session): d = 2048, 24 layers, batch 8, fp32;
  resident-fraction sweep at `comp_repeats = 1` and `comp_repeats` sweep at
  R_C = 14/24, with policies `sync_pageable`, `sync_pinned`, `overlap_pinned`
  and the `resident` reference. Each window records isolated `T_comp` and
  `T_transfer` re-measured inside the window, the end-to-end step time and the
  step energy.

## Honest limits

NVML power/energy is **board-level** (GPU die, GDDR6 memory and voltage
regulation); it is not a chip-only, HBM-only or DRAM-interface measurement and
excludes host CPU/DRAM energy. Idle board power (26.5–38.6 W) is measured and
reported; the main text quotes gross energies, and the supplementary table
also lists idle-subtracted values. No production serving stack, real model
checkpoint, chip-level sensor or second GPU architecture was measured.
