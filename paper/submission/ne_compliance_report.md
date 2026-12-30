# Nature Electronics pre-submission audit — 2026-12-24 (updated 2026-12-30 after mock-review hardening)

> **2026-12-30 update.** This report was written for the 2026-12-24 round-7 state and is kept as history. The 2026-12-30 hardening against the Orion mock review changed: the design law is rescoped to one T4 board; invalid uncached-decode values are removed (Table 2 decode row now the corrected cached path: 27.4 ± 0.1 ms resident, 8.3×; OPT-6.7B 90.5 ms / 6.04 J); DRAM I/O reference is 20–40 pJ/bit (1.3–2.6 nJ per 64-bit access; Table 1 recomputed to 22.4–44.8 J, ratios 178–3200, crossover 2.8–50 FLOP/byte); the prior-history disclosure now includes NATMACHINTELL-A26073965 (2026-07-20); the AI-use statement includes the earlier claude.ai chat interface; the cover letter is one page; main text is 3,482 words. Details and evidence: `hardening_audit_2026-12-30.md`.

Target: *Nature Electronics* (ISSN 2520-1131), **Article**, **traditional
subscription** publishing route (₩0 APC). Rules verified on
nature.com/natelectron (content types, submission guidelines, initial
formatting, AIP and formatting, publishing options, editorial policies and AI
policy) on 2026-12-24.

Prior history: `NATMACHINTELL-A26073965` (desk rejected 2026-07-20), `NCOMMS-26-105117` (withdrawn 2026-12-17) and
`NATCOMPUTSCI-26-5657` (desk rejected 2026-12-24 06:07 KST). All are disclosed
in `cover_letter_NE.md`.

## Format compliance (automated)

`python paper/check_submission.py` (NE profile) checks and passes:

| Requirement | NE Article guideline | Manuscript |
|---|---|---|
| Main text (no abstract/Methods/references/legends) | typically up to 3,500 words | **3,482 words** (2026-12-30) |
| Abstract | approximately 150 words, unreferenced | **150 words**, no citations |
| Display items | up to 6 figures and/or tables | **6** (Fig. 1, Table 1, Fig. 2, Table 2, Fig. 3, Table 3) |
| Structure | Introduction (no heading) → short topical headings → Conclusions → Methods (subheadings) | as required: 6 topical `\section*` headings, `Conclusions`, 15 Methods subsections |
| References | typically up to 50; titles required for Articles | **50** entries, all with titles; sequential numbering; DOI/arXiv registry check 43/43 |
| Website URLs | parenthetical in main text | IEA and Epoch AI URLs in the Introduction; removed from their bib entries |
| Data availability | standalone, after Methods | `section/080_data_availability.tex` |
| Code availability | standalone, after Data availability, before references | `section/085_code_availability.tex` |
| Title | no numeric limit | 10 words / 73 characters |

`python paper/check_build.py --references` reports 0 overfull boxes, 0 undefined
references or citations, 50 references cited and printed, 43/43 DOI/arXiv
identifiers registered. Built PDFs (before the 2026-12-30 rebuild; rebuilt 49 pp. / 31 pp. with Tectonic-XeTeX, see `hardening_audit_2026-12-30.md`): `paper/main.pdf` (48 pp.) and
`paper/supplementary.pdf` (31 pp., including the Round-2 Supplementary Note and
Supplementary Tables 4–5, the Round-3 note and Supplementary Tables 6–8, the
Round-4 note and Supplementary Tables 9–15, the Round-5 note and
Supplementary Tables 16–22, the Round-6 note and Supplementary
Tables 23–27, and the Round-7 note and Supplementary Tables 28–30). `paper/check_aip.py --compile` verifies a
single-file TeX dry run with the 50 `.bbl` entries inlined.

Figure lettering is inside the 5–7 pt range NE asks for (all figures drawn at
their printed width, type ~5.7–6.5 pt). Fig. 2 (new) is drawn from datasheet
and literature constants; its caption and the text state that no data are
measured.

## Scientific reporting

- **Evidence boundary explicit**: one processor (Xeon Platinum 8370C,
  virtualised), three legacy single-session accelerator sweeps (NVIDIA T4 and
  A100, Google TPU v5e; per-point summaries only), two sessions of GPT-2
  medium disk-tier decoding on one shared virtual machine, and — new in round
  2 — two independent Kaggle Tesla T4 sessions with **measured board-level NVML
  energy** and a fixed-policy comparison (raw per-window JSONL records,
  `code/results/gpu_energy/`; protocol `gpu_energy_protocol.md` committed at
  `5e28550` before measurement; script SHA-256 `8704f00b…`). No
  device/circuit/silicon data, no chip-only energy sensor, no production
  serving-stack results.
- **New analytical electronics context (clearly labelled, not measured)**:
  Section “Memory tiers and the energy floor”, Table 1, Fig. 2 and Eq. (6).
  Vendor specifications retrieved 2026-12-24: NVIDIA H100 SXM (80 GB HBM3,
  3.35 TB/s, 67 TFLOPS FP32), NVIDIA H200 SXM (141 GB HBM3e, 4.8 TB/s, 67
  TFLOPS FP32), AMD Instinct MI300X (192 GB HBM3, 5.3 TB/s, 163.4 TFLOPS FP32),
  NVIDIA Jetson AGX Orin 64GB (64 GB LPDDR5, 204.8 GB/s, 5.32 TFLOPS FP32).
  Energy values from Horowitz (2014) and O'Connor et al. (2017): SRAM
  0.16–1.6 pJ/bit, HBM2 3.9 pJ/bit (on-package reference; HBM3/HBM3e not
  assumed equal), off-chip DRAM 20–40 pJ/bit (1.3–2.6 nJ per 64-bit access), 0.1/0.9 pJ per 32-bit int/FP add.
  All constants, sources and retrieval date are committed in
  `code/results/hardware_context/hardware_tiers.json`; the table, macros and
  figure are regenerated by `code/experiments/hardware_context.py`.
- **Uncertainty**: all 14 processor points now reported with mean ± s.d. and
  95% percentile bootstrap CI (Supplementary Table 1, generated by
  `export_paper_results.py`). Cell-level bootstrap of R_B for both two-tier
  sessions (`rb_uncertainty.py`): 1/16 cells in session 1 (batch 128, 12
  pinned blocks: R_B=0.98, 95% CI 0.94–1.02) and 0/16 in session 2 have an
  interval containing θ_B=1; 15/16 and 16/16 overlap labels are stable to
  resampling. θ_C sensitivity (Supplementary Table 2) retained.
- **Accelerator robustness**: every capacity-limited point (15) and the fastest
  measured point comparison are tabulated; Table 2 now shows both ratios
  (vs resident and vs fastest). The resident-point timing artifact on A100/TPU
  is acknowledged.
- **Measured GPU energy (new)**: NVML cumulative energy counter (mJ) + 19 Hz
  `power.draw`; 4 MiB L2-resident streaming 326.5 GB/s at 21.6 pJ/bit gross vs
  512 MiB device memory 277.2 GB/s at 30.8 pJ/bit; pinned host→device 12.4 GB/s
  at 449 pJ/bit vs pageable 4.7 GB/s at 897 pJ/bit; layered probe resident
  2.19 ms / 0.144 J → R_C=0 pinned sync 34.7 ms / 1.73 J (pageable 90.1 ms /
  3.49 J; pinned overlap 32.7 ms / 1.60 J); 1.58 J increment is 25–126× the
  Eq. 6 floor for those bytes. Board-level caveat (die + GDDR6 + VRM; idle
  baseline 26.5–38.6 W reported) stated in Methods, captions and SI.
- **Overlap and policy comparison (new)**: additive T_comp+T_transfer held
  within 6.4% (≤1.6% pinned); pinned double-buffered overlap matched the ideal
  1+min(R_B,1/R_B) within 1.7% for R_B<1 (speed-up 1.06–1.69×) but reached only
  1.30–1.34× against 1.56–1.86× ideal at R_B=0.6–1.8; the disk-tier failure and
  non-reproduction stand as a negative result — both reported without averaging.
- **Session reproducibility (T4)**: two independent Round-2 sessions had
  identical script SHA-256; point-mean step latencies differed by a median of
  0.3% and at most 6%; n=10 windows/point/session (n=20 pooled), 95% bootstrap
  CIs (10,000 resamples, seed 20261224) in Supplementary Table 5.
- **Round-3 additions**: a preregistered second T4 session (1,020 raw per-window
  records; script SHA-256 `3f6a7ac4…` matched to the run log) reproduced the
  synthetic probe (median point difference 0.2%, maximum 22.9%), cross-checked
  the cumulative energy counter against the trapezoidal power integral (median
  100.4%) and the PCIe RX counter against achieved bandwidth (r=1.00), measured
  two T4 boards streaming concurrently (29.5 vs 30.4 pJ/bit at 512 MiB) and
  float16/float32 streaming (both 30.0 pJ/bit), and offloaded the released
  OPT-350M checkpoint (24 decoder layers, fp32; last-position logits identical
  to the resident forward at all 32 point groups). Residency direction held for
  pageable (2.12×) and pinned synchronous (1.19×); pinned overlap matched the
  resident time (0.98×), reported as a non-strict direction. Movement increments
  exceeded the 20 pJ/bit Eq. (6) floor at 16/24 offloaded points (all 14
  synchronous points, 1.5–316×); the 8 points below are overlapped
  configurations (7 negative increments, −1.7 to −0.04 J, one small positive
  below the floor), attributed to the 6% point-to-point resident variation under
  the 70 W board power cap (SM clocks 570–1590 MHz, throttle register non-zero in
  88% of real-model windows). A Tesla P100 request was retired by Kaggle in
  favour of T4×2 and host `intel-rapl` domains were absent: no HBM2 or
  host-DRAM energy is claimed. Supplementary Tables 6–8.
- **Round-4 additions**: a fourth preregistered T4×2 session (416 raw per-window
  records; script SHA-256 `046aa946…` matched to the run log) measured the
  design levers behind the same ratios: GPU0→GPU1 copy 9.9 GB/s / 942.6 pJ/bit
  gross (idle-subtracted 152.1) vs pinned host→GPU 12.3 GB/s / 410.4 pJ/bit;
  OPT-350M 12/12 dual-package shard 83.7 ms vs host pinned sync 136.5 ms and
  resident 108.7 ms, with 144× less moved data but 9.79 J vs 9.22 J and 7.37 J
  step energy (the predicted energy saving did not appear; reported); precision
  scaling 1209 → 605 → 304 MB with fp16 21.7 ms and max |Δlogit| 0.0316, int8
  139.9 ms and max |Δ| 0.457, fixed-budget residency 0.44 → 0.89 → 1.00 and
  offloaded R_B 2.20 → 0.63; OPT-1.3B resident prefill 445.6 ms (0.87 ms and
  0.057 J per token) vs decode 22.3 ms and 1.45 J per token, offloaded decode
  R_B 0.12–0.24 (all < 1; sync 9.8× resident, overlap 1.11×), exact logits; board
  power limit not modifiable (recorded verbatim), throttle active in every
  window, energy per token varied 1.51×; datasheet design map (70B on 80 GB:
  828 GB/s prefill vs 423,857 GB/s decode for R_B=1). No silicon fabricated;
  the design map is labelled an analytical projection. Supplementary Tables 9–15.

- **Round-5 additions**: a fifth preregistered T4×2 session (516 raw per-window
  records) added the host x86 CPU as a second architecture (memory hierarchy
  bandwidth; OPT-350M CPU inference; host RAPL absent, so CPU energy is not
  reported), the released OPT-2.7B and OPT-6.7B-class fp16 checkpoints resident
  and host-pinned (measured projection errors of the X6 formula: compute −75%,
  transfer −5%, $R_B$ −74%; corrected 70B H100 thresholds 209 GB/s prefill and
  106,758 GB/s decode), the two Round-4 protocol gaps (OPT-1.3B fp16 prefill
  point; decode $f=0$–0.75 grid with capacity-limited points 16.1× resident),
  batch (B=1→8 lifts $R_B$ 2.63→16.91) and KV-cache sweeps, per-board idle power
  (32.4 W) with the idle-floor crossover law (re-evaluated in Round 6 with the
  Round-6 idle power: $s^*=2.63$ vs measured 1.30; energy ratio predicted
  within −7.6%), and an energy-versus-bandwidth-density boundary
  (measured host pinned 71.1/410 pJ/bit vs literature HBM2 3.9 pJ/bit; one
  14 GB fp16 pass: 0.44 J HBM2, 8.0–46 J host pinned). A TPU v5e-8 capability
  kernel remained queued without allocation and returned no data (recorded).
  Supplementary Tables 16–22; main text 3,498 words; abstract 150 words;
  98 tests passed (2 skipped). No device, circuit, silicon or interposer was
  fabricated; the boundary table labels measured, literature and datasheet rows
  separately.

- **Round-6 additions (and correction)**: a sixth preregistered protocol and
  session pair. The first session's decode steps ran without an effective KV
  cache — `transformers` 5.20.2 accepts and ignores `cache=` (the argument is
  `past_key_values`) — which was found in re-analysis (the nominal bytes at the
  largest point implied 574 GB/s, above the 320 GB/s device specification) and
  is recorded in the protocol amendment; its decode records (and the affected
  Round-4/Round-5 decode records) are archived, labelled and excluded from the
  decode evidence, while their prefill records remain valid. The corrected
  session (`r6b_t4`, 652 per-window records; cache call accepted only if the
  cache length grew; position ids clamped past OPT `max_position_embeddings`)
  provides: a unified cross-architecture design law (achieved throughput
  12.7/2.9 TFLOPS fp16/fp32, streaming fraction 0.40, dynamic energy 1.50/10.1
  pJ per FLOP and 80.1 pJ/bit; energy LOMO median 5.8%, prefill T_comp 7.6%,
  synchronous step 8.4%, all-phase T_comp 27.3%; offload boundary
  `f* = T_comp·B_slow/W_dec` agreeing 59/59; per-session idle power in the
  energy law), a batched KV-cache decode grid on OPT-1.3B fp16 ($B\cdot S$ to
  16,384 tokens; resident 14.2→64.4 ms, sync 111.0→157.9 ms, $R_B$ 0.16→0.94,
  energy per token 1.41→0.27 J, logits exact; `(16,2048)` OOM recorded), a
  second model family Qwen2.5-1.5B (GQA; 12.5 TFLOPS prefill, κ 0.193, KV
  28,672 B/token, transfer predicted within 0.45%), a second-session repeat
  (idle 28.5 W vs 32.4 W; prefill step spread median 3.7%), and the corrected
  re-measurement of the Round-5 decode blocks (OPT-1.3B fp32 decode grid;
  OPT-350M KV sweep 14.9→19.6 ms ×1.32, withdrawing the Round-5 flat KV
  statement). The TPU v5e-8 slot is still held by the queued Round-5 TPU
  kernel (push refused: "Maximum batch TPU session count of 1 reached"); no
  TPU data exist. New measured Fig. 1 (design law, four panels); main text
  3,417 words; abstract 150 words; 107 tests passed (2 skipped). No device,
  circuit, silicon or interposer was fabricated.

- **Round-7 additions (final)**: a seventh preregistered protocol (committed at
  `d2c0b04` before measurement) with three dated amendments written before each
  re-run (`4842070` catches an offload CUDA OOM inside the block and keeps the
  resident records, adds batch-extended boundary candidates and splits the two
  blocks into separate kernels; `6a1793a` builds the Z2B KV cache with
  128-token chunked prefill and records the chunked/full-prefill check;
  `590c770` re-runs Z2B with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).
  Three failed attempts with zero records are archived
  (`run_info_r7_t4_attempt1.json`, `run_info_r7_z2b_attempt2.json`,
  `run_info_r7_z2b_attempt3.json`). Two kernels completed:
  `geunsiklim/orion-r7-z2b` (session `r7_z2b`, 40 per-window records) and
  `geunsiklim/orion-r7-z3d` (session `r7_z3d`, 80 records), both with probe
  SHA-256 `a722064c…`. Results: (i) **clock-aware dynamic-energy law** (W1,
  analysis of the committed Round-4–6 records; in-window mean SM clock
  362–1590 MHz vs post-window snapshot 723–1590 MHz, Spearman 0.64; throttle
  register non-zero in 81% of samples; temperature 64–81 °C): dynamic energy
  per byte scales as θ² (DVFS, γ=2 fixed), lowering LOMO median/p90/max from
  5.8/46.4/131.0% to **4.0/18.4/48.2%** and LORO max from 131.4% to **48.1%**
  (γ fitted in-fold: median 2.0; sensitivity monotone from γ=0 to γ=2, rising
  again at 2.5); temperature shows no residual correlation (Spearman 0.03);
  against the measured window power the dynamic-energy prediction agrees to
  8.1% median / 36.7% p90 / 90.8% max (Pearson 0.992, n=90); throughput is
  clock-invariant (fitted α = 0.0 fp16/fp32; α=1 degrades LOMO median to
  85.3%; β=1 degrades the maximum to 539%) — a recorded negative result for
  the clock-scaling hypothesis; (ii) **reachable batched KV boundary** (W2,
  OPT-1.3B fp16, 10 candidates of 24,576–32,768 tokens): (16,1536) and
  (12,2048) feasible at B·S = 24,576 tokens (KV 2.00× weights, peak 13.22 GB,
  R_B = 1.34, logits exact, restore check 0.0); 8 further candidates raised
  CUDA out-of-memory by 24–118 MiB (messages recorded verbatim); the chunked
  vs full-prefill check on a (2,512) prompt recorded max|Δlogit| = 3.1×10⁻²
  with exact cache length; (iii) **third and fourth families** (W3):
  SmolLM2-1.7B (1.71 B, 24 layers, 32 KV heads of 64, multi-head → KV/token
  equals OPT-1.3B's 196,608 B, (B·S)* = 16,385 tokens) through the full
  six-point layout — prefill 16.3 TFLOPS (κ 0.250), transfer time within
  −3.9%, sync/resident 1.88× prefill and 6.38× decode, logits exact;
  out of sample (fitted on OPT + Qwen2.5 only: A_fp16 11.6 TFLOPS, ψ 0.35)
  T_comp error median 33.2% (max 42.6%), step energy median 8.2% / max 37.8%
  at γ=2 against 7.8% / 68.6% at γ=0, R_B max 48.4%. Mistral-7B-v0.3
  (7.25 B, 32 layers, GQA 8 KV heads of 128 → 131,072 B/token, 1.5× smaller
  than OPT, (B·S)* = 106,500 tokens) loaded on one board and was measured
  resident only (host-pinned offload CUDA OOM recorded verbatim); prefill
  16.2 TFLOPS (κ 0.249), decode 73.1 ms/token (4.92 J); out-of-sample
  clock-aware energy median 10.7% (max 19.2%) against 123.9% for γ=0;
  (iv) **TPU v5e-8 capability kernel still QUEUED** after six hours with no
  cancel control in the UI — the account's single batch-TPU slot stayed
  occupied and no TPU data exist. New Round-7 SI tables 28–30 and the
  two-panel clock-law figure `paper/figures/orion_clock_law.png`; main text
  3,499 words; abstract 150 words; 117 tests passed (2 skipped). No device,
  circuit, silicon or interposer was fabricated.

## Availability statements

- **Data availability** names the repository tag `ne-review-2026-12-24-r7`, the
  result directories (`cpu_probe`, `colab_probe`, `disk_tier`,
  `gpu_energy`, `gpu_energy_r3`, `gpu_energy_r4`, `gpu_energy_r5`, `gpu_energy_r6`, `gpu_energy_r7`, `hardware_context`), what each contains
  (including raw per-window T4 NVML records and the Round-3/Round-4 capability/clock/
  throttle/PCIe fields), the missing raw traces of the legacy accelerator
  sweeps, and the threshold-sensitivity / R_B-bootstrap summaries. Archive
  metadata (`CITATION.cff`, `.zenodo.json`, `SHA256SUMS.txt`) is prepared; no
  archive DOI is assigned.
- **Code availability** names the repository, MIT licence, measurement and
  analysis scripts including `hardware_context.py` and `rb_uncertainty.py`, and
  the README's checklist coverage.
- A persistent archive DOI deposit (Zenodo or Code Ocean) is the author's next
  step for the version of record.

## Declarations

- Author contributions, competing interests (none), funding (“no specific
  funding”) present.
- AI use disclosed in Methods (“Use of AI tools and data provenance”); AI
  tools are not authors; the author is accountable.
- No reporting summary required for this research type.
- No Extended Data used; SI is a standalone combined PDF (23 pp.).

## Journal-specific items for the corresponding author

1. **Publishing route:** select traditional subscription at acceptance to keep
   the APC at zero; do not select Gold OA (£9,390 / $12,850 / €10,850).
2. **Code peer review:** the NE portal will request the Nature Portfolio
   Software submission checklist because code is central to the claims; the
   answer text is in `CODE_SOFTWARE_CHECKLIST_GUIDE.md` and the readiness
   summary in `NE_SUBMISSION_CHECKLIST.md`.
3. **Version of record:** commit the exact version and tag it
   `ne-review-2026-12-24-r5`; deposit that tag in a persistent repository and add
   the DOI to Data/Code availability before acceptance.
4. **Portal history disclosure:** the portal will ask whether the manuscript
   was discussed with NE editors or submitted elsewhere; disclose
   `NCOMMS-26-105117` (withdrawn 2026-12-17) and `NATCOMPUTSCI-26-5657`
   (desk rejected 2026-12-24 06:07 KST), as in the cover letter.
5. **Final TeX at AIP:** NE asks for a single TeX file with references copied
   from the .bbl and standard class files; the current Springer Nature template
   is acceptable for initial submission and will be reformatted at AIP.
6. **Do not submit yet:** the task brief requires the author's review and
   go-ahead before any login or submission on `mts-natelectron.nature.com`.

No editorial outcome can be guaranteed. The remaining scientific limitation is
the small, synthetic, non-replicated measurement scope and the absence of
measured power/energy or hardware/silicon data.
