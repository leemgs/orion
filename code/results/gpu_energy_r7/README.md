# Round-7 measurements (NVIDIA Tesla T4 ×2): clock-aware dynamic-energy law, reachable batched KV-cache boundary, third and fourth model families

Protocol (committed **before** any Round-7 measurement at `d2c0b04`; it carries
three dated amendments written before each re-run at `4842070`, `6a1793a` and
`590c770`): [`paper/submission/gpu_energy_r7_protocol.md`](../../../paper/submission/gpu_energy_r7_protocol.md).

## Attempts (three failed with zero records, two used)

| attempt | kernel | UTC | records | outcome |
|---|---|---|---|---|
| 1 | `geunsiklim/orion-r7-t4` (one combined kernel) | 09:37:31–09:42 | **0** | Mistral-7B resident prefill/decode ran; the host-pinned offload setup raised CUDA OOM (`Tried to allocate 20.00 MiB`) and the exception discarded the 20 resident window records; the Z2B block then OOM'd at every candidate. `run_info_r7_t4_attempt1.json` (SHA-256 `b84e83c6…`) |
| 2 | `geunsiklim/orion-r7-z2b` (isolated boundary block, full prefill) | 09:58:16–09:59:38 | **0** | all 10 boundary candidates OOM (11.97–12.62 GiB allocated, 2.38–1.72 GiB reserved); eager-attention score buffer of a full-length prefill set the ceiling. `run_info_r7_z2b_attempt2.json` (SHA-256 `01d9f3ad…`) |
| 3 | `geunsiklim/orion-r7-z2b` (128-token chunked prefill cache) | 10:02–10:03 | **0** | all 10 candidates still OOM by 24–118 MiB (allocator fragmentation reserve 1–2 GiB). `run_info_r7_z2b_attempt3.json` (SHA-256 `25ad5fe1…`) |
| 4 (used) | `geunsiklim/orion-r7-z2b` (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) | 10:07:17–10:11:16 | **40** | 2 candidates feasible, 8 OOM |
| 5 (used) | `geunsiklim/orion-r7-z3d` (third/fourth family) | 10:04:20–10:10:53 | **80** | SmolLM2-1.7B six-point layout + Mistral-7B-v0.3 resident |

Both used sessions were run with `code/experiments/gpu_energy_r7_probe.py`
SHA-256 `a722064c325f7669cdab2d6e0faa6a5313c53f418ed0e981e6007c60e1d6d07d`
(identical to the committed probe file), driver 580.178.04, power limit
70.0 W, `--skip Z3D` / `--skip Z2B` respectively. The three failed attempts
contributed no measurement value to any analysis.

## Files

- `records_r7_z2b.jsonl` (114,499 bytes; SHA-256 `d29baa05…`) and
  `run_info_r7_z2b.json` (SHA-256 `1ab4763a…`) — session `r7_z2b`:
  `kv_batch_decode` 40 (2 feasible points × 2 policies × 10 windows), the
  chunked/full-prefill check (`max|dlogit| = 3.125e-2` on a (2,512) prompt,
  cache length 512), and the 8 recorded CUDA OOM messages.
- `records_r7_z3d.jsonl` (194,521 bytes; SHA-256 `cf8c5701…`) and
  `run_info_r7_z3d.json` (SHA-256 `8da5b7ab…`) — session `r7_z3d`:
  `scale_prefill` 40 + `scale_decode` 40 (Mistral-7B-v0.3 resident prefill and
  decode = 20; SmolLM2-1.7B resident / sync_pinned / overlap_pinned ×
  prefill / decode = 60). `offload_error` for Mistral-7B-v0.3 is recorded
  verbatim in the run info.
- `summary.json` — Round-7 analysis (`analyze_gpu_energy_r7.py`); includes the
  Round-6 `z1` block unchanged (reproduced exactly), `r7.z5_clock` (W1 on the
  90 committed points), `r7.z5_clock_ext` and `r7.z1_ext` (102 points), `r7.z2b`,
  `r7.z3d`, provenance and kernel metadata.
- `run_info_r7_t4_attempt1.json`, `run_info_r7_z2b_attempt2.json`,
  `run_info_r7_z2b_attempt3.json` — archived failed attempts (0 records).

## Headline results (all from committed records; see `summary.json`)

- **W1 clock-aware dynamic-energy law** (no new measurement; uses the
  in-window `clock_samples_mhz`, `power_samples_w`, `temp_samples_c`,
  `throttle_samples` series already stored with the Round-4–6 windows).
  90 points: window-mean SM clock 362–1590 MHz, post-window snapshot
  723–1590 MHz (Spearman 0.64), θ ∈ [0.23, 1.00], board power 50.5–67.7 W,
  temperature 63.7–81.4 °C, throttle register non-zero in a mean fraction
  0.81 of samples. Fitting the dynamic energy per moved byte as
  `e_mem·θ^γ` with γ = 2 fixed (DVFS) lowers the held-out energy error from
  LOMO 5.8 / 46.4 / 131.0 % (median / p90 / max; LORO max 131.4 %) to
  **4.0 / 18.4 / 48.2 %** (LORO median 4.8 %, p90 18.9 %, max 48.1 %);
  coefficients e_flop 2.10 (fp16) / 11.1 (fp32) pJ, e_mem(θ=1) 97.4 pJ/bit.
  γ fitted in-fold: median 2.0 (folds 1.0–2.5), LOMO 3.6 / 36.1 / 87.2 %.
  γ sensitivity LOMO p90 / max: 0 → 46.4/131.0, 0.5 → 36.0/114.6, 1 → 29.1/87.2,
  1.5 → 25.2/63.3, 2 → 18.4/48.2, 2.5 → 21.0/52.6. Temperature residual
  Spearman 0.26 (γ=0) → 0.03 (θ² form). Window-power validation: n=90,
  median 8.1 %, p90 36.7 %, max 90.8 %, Pearson 0.992. Throughput is
  clock-invariant: fitted α = 0.0 (fp16 and fp32); α=1 gives LOMO median
  85.3 % (rejected); β=1 gives LOMO max 539 % (rejected).
- **W2 reachable batched KV-cache boundary** (OPT-1.3B fp16, corrected cached
  decode, 128-token chunked prefill): candidates 24,576–32,768 tokens.
  Feasible: (16,1536) and (12,2048) — B·S = **24,576 tokens**, KV 2.00× the
  weights, peak 13.22 / 13.07 GB, step 85.5 / 88.4 ms resident, T_comp
  122.9–132.1 ms, T_transfer 98.5 ms, synchronous **R_B = 1.34 / 1.33**,
  energy per token 0.36 / 0.50 J, logits exact (0.0), restore check 0.0.
  OOM (24–118 MiB short, message verbatim): (16,1792), (14,2048), (16,1920),
  (24,1024), (32,768), (48,512), (32,1024), (64,512).
- **W3 third family** — SmolLM2-1.7B (1.71 B, 24 layers, 32 KV heads of 64,
  multi-head, RoPE/SwiGLU/RMSNorm), complete six points, logits exact:
  prefill 16.3 TFLOPS (κ 0.250), transfer time −3.9 % of D/B_slow, sync/resident
  1.88× (prefill) and 6.38× (decode), KV 196,608 B/token (same as OPT-1.3B),
  (B·S)* = 16,385 tokens. Out of sample (constants fitted on OPT + Qwen2.5
  only: A_fp16 11.58 TFLOPS, ψ 0.35): T_comp median 33.2 % (max 42.6 %);
  step energy median 8.2 % / max 37.8 % (γ=2) vs 7.8 % / 68.6 % (γ=0);
  R_B max 48.4 %.
- **W3 fourth family / anchor** — Mistral-7B-v0.3 (7.25 B, 32 layers, GQA
  8 KV heads of 128, KV 131,072 B/token = 1.5× smaller than OPT, (B·S)* =
  106,500 tokens): loaded on one board; host-pinned offload OOM recorded; resident
  prefill 441.4 ms at 16.2 TFLOPS (κ 0.249), resident decode 73.1 ms/token
  (4.92 J); out of sample (OPT+Qwen2.5 constants) T_comp median 65.2 %, energy
  median 10.7 % / max 19.2 % (γ=2) against 123.9 % (γ=0); logits exact.
- **Extended 102-point law** (`z1_ext`, includes the 12 Round-7 points):
  energy LOMO 7.8 / 40.7 / 123.9 %, LORO max 135.6 %; offload boundary
  65/65 agree; with γ=2: LOMO 4.7 / 20.9 / 48.0 %.
- **W4 TPU**: `orion-r5-tpu-cap` still QUEUED after 6 h, no UI cancel
  control; no TPU data exist.

## Reproduce

```bash
python code/experiments/analyze_gpu_energy_r7.py            # summary.json + macros + SI tables 28–30 + clock figure
python -m pytest code/tests/test_analyze_gpu_energy_r7.py -q
```

The analysis re-runs the Round-6 analysis on the committed Round-4–6 records
(its `z1` block is identical) and adds the Round-7 blocks; `python -m pytest
code/tests -q` checks that `code/results/gpu_energy_r7/summary.json` equals the
recomputed analysis and that the probe hash of both sessions equals the
committed probe file.
