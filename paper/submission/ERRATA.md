# Errata and corrections — ORION (Nature Electronics submission)

This file records corrections applied to the manuscript, its supplementary
information and its documentation. No correction changes a measured record,
adds a measurement, or fabricates a data point: every measured number still
comes from the committed JSON/JSONL records under `code/results/`, and the
analytical constants are labelled as such.

## E1. Off-chip DRAM access energy: 10–20 → 20–40 pJ/bit (Horowitz 2014)

- **What was wrong.** An earlier draft of Table 1, Fig. 2 and the main-text
  section "Memory tiers and the energy floor" quoted **10–20 pJ/bit** for
  off-chip DRAM I/O.
- **Correction.** Horowitz, "Computing's energy problem (and what we can do
  about it)", *ISSCC 2014*, DOI `10.1109/ISSCC.2014.6757323` reports
  1.3–2.6 nJ per 64-bit access, i.e. **20–40 pJ/bit** (1.3 nJ / 64 bit =
  20.3 pJ/bit; 2.6 nJ / 64 bit = 40.6 pJ/bit). The value was checked against
  the ISSCC 2014 text/slides (and the DOI resolves to the paper).
- **Where it was propagated.** `code/results/hardware_context/hardware_tiers.json`
  was updated, and all outputs derived from it were regenerated
  (`paper/generated_hardware_context.tex`, `paper/generated_hardware_table.tex`,
  `paper/figures/orion_hardware_context.png`): the off-chip DRAM floor for one
  70-billion-parameter fp16 weight pass (140 GB) is **22.4–44.8 J** (previously
  11.2–22.4 J), the DRAM-to-32-bit-arithmetic ratio **178–3200**, and the
  energy-equal arithmetic intensity **2.8–50 FLOP/byte**. Table 1, the Fig. 2
  label and the main text carry the corrected values.
- **Historical preregistration records are preserved unmodified.** The
  preregistered protocol documents
  `paper/submission/gpu_energy_protocol.md`,
  `gpu_energy_r3_protocol.md`, `gpu_energy_r4_protocol.md`,
  `gpu_energy_r5_protocol.md`, `gpu_energy_r6_protocol.md`,
  `gpu_energy_r7_protocol.md` and `disk_tier_protocol.md` are immutable
  records of what was registered before each measurement session. Where the
  earlier protocols (`gpu_energy_protocol.md`, `gpu_energy_r3_protocol.md`,
  `gpu_energy_r4_protocol.md`, `gpu_energy_r5_protocol.md`) quote the original
  **10–20 pJ/bit** reading, that text is kept as the historical record and is
  **not** the current analysis value. The current manuscript, the SI and
  `hardware_tiers.json` use 20–40 pJ/bit.
- **No measured value changed.** The measured Tesla T4 streaming anchor
  (30.8 pJ/bit board gross, 16.2 pJ/bit incremental, 512 MiB, n = 20 windows)
  falls inside the corrected 20–40 pJ/bit published range.

## E2. KV-cache decode path (recorded in the session-6 protocol amendment)

A post-session audit found that decode steps of the earlier sessions
(sessions 4–5 and the first session-6 run) had used an ineffective cache call:
`transformers` 5.20.2 accepts and silently ignores `cache=`; the argument is
`past_key_values`. Those decode records remain archived and are labelled
superseded; every decode value in the manuscript comes from the corrected
cached path (`code/results/gpu_energy_r6/records_r6b_t4.jsonl`, cache length
verified to grow). Prefill records are unaffected. The correction is recorded
in `gpu_energy_r6_protocol.md` (post-session correction/amendment) and
`gpu_energy_r6_audit.md`.

## E3. 2026-12-30 mock-review hardening

A point-by-point revision against the 2026-12-30 Nature Electronics mock
review (W1–W10): one-board scope of the design law, removal of superseded
uncached-decode values, explicit error tails, reference updates, and a
one-page cover letter. The full record is `hardening_audit_2026-12-30.md`.
No measured record was edited.

## E4. 2026-12-31 display-item and diagnostics update

- Table 1 and Fig. 2 now carry a clearly labelled **measured** Tesla T4 anchor
  beside the analytical datasheet rows/bars (device capacity 16.1 GB from
  NVML; 512 MiB streaming read 277.2 GB/s at 30.8 pJ/bit board gross, 16.2
  pJ/bit incremental, n = 20 windows; pinned host link 410 pJ/bit and PCIe peer
  copy 943 pJ/bit board gross; resident checkpoint weight bytes). The
  analytical rows/bars are unchanged in basis and remain labelled analytical.
- New diagnostic re-analysis of committed records only:
  `code/experiments/robustness_diagnostics.py` →
  `code/results/diagnostics/robustness_diagnostics.json`,
  Supplementary Table 31 (sign-test sensitivity and bootstrap intervals of the
  design-law leave-one-model-out error tail). No new data were measured.
