# Nature Electronics — Submission Readiness and Software Checklist

**Manuscript:** “Separating memory capacity from data movement in neural network inference”
**Author:** Geunsik Lim (College of Information and Communication Engineering, Sungkyunkwan University, Suwon, South Korea; ORCID 0000-0003-1845-7132; leemgs@g.skku.edu)
**Target:** *Nature Electronics* (ISSN 2520-1131), **Article** (primary research), **traditional subscription route (₩0 APC)**
**Status (2026-12-24, post-round-3):** prepared and verified locally; **NOT submitted on `mts-natelectron.nature.com`** — awaiting the author's review and go-ahead. Round-3 additions: preregistered second T4 session with 1,020 raw per-window records (auxiliary counter cross-checks, T4×2 multi-board concurrency, float16/float32 sensitivity, released OPT-350M checkpoint offloading with exact-logit verification, `accelerate` reference); Supplementary Tables 6–8; Data/Code availability and cover letter updated. A Tesla P100 (HBM2) was requested via `machine_shape: NvidiaTeslaP100` but Kaggle reported the shape as retired and substituted T4×2 (recorded); host RAPL domains were absent. Round-2: preregistered Tesla T4 NVML energy telemetry and fixed-policy comparison in two independent sessions (raw per-window records), Table 2 uncertainty/session footnotes, Fig. 3 caption both-session n, archive metadata (`CITATION.cff`, `.zenodo.json`, `SHA256SUMS.txt`), AIP single-file dry run (`paper/check_aip.py`).
**Version of record for review:** repository `https://github.com/leemgs/orion`, tag `ne-review-2026-12-24-r3` (the commit the tag points to is the submitted version).

---

## 1. Prior submission history (to disclose in the cover letter / portal)

| Journal | ID | Outcome | Date |
|---|---|---|---|
| Nature Communications | `NCOMMS-26-105117` | withdrawn by the author | 2026-12-17 |
| Nature Computational Science | `NATCOMPUTSCI-26-5657` | editorial desk rejection, no external review (insufficient advance / broad readership) | 2026-12-24 06:07 KST |

No related manuscript is under consideration or in press elsewhere. The prior history, subscription choice and no-dual-submission statement are in `cover_letter_NE.md`.

---

## 2. Format compliance (verified 2026-12-24 against nature.com/natelectron)

| Requirement | NE Article guideline | This manuscript | Status |
|---|---|---|---|
| Main text | typically up to 3,500 words (excl. abstract, Methods, references, legends) | **3,497 words** | pass |
| Abstract | approximately 150 words, unreferenced | **147 words**, no citations | pass |
| Display items | up to 6 figures and/or tables | **6**: Fig. 1, Table 1, Fig. 2, Table 2, Fig. 3, Table 3 | pass |
| Structure | Introduction (without heading) → a few short topical headings → Conclusions → Methods (subheadings) | Introduction (no heading) → 6 short topical headings → Conclusions (no subheadings) → Methods (9 subsections) | pass |
| References | typically up to 50; titles required for Articles; numbered sequentially | **50** entries, all with titles, sequential `unsrtnat`; DOI/arXiv ids registry-checked (43/43 registered) | pass |
| Website URLs | parenthetical in main text, not reference list | IEA and Epoch AI URLs moved to the Introduction; doi.org/arXiv identifiers remain as reference identifiers | pass |
| Data availability | standalone, after Methods | `section/080_data_availability.tex` | pass |
| Code availability | standalone, after Data availability, before references | `section/085_code_availability.tex` | pass |
| Extended Data | optional (≤10) | none used; derivations/tables in standalone SI (`supplementary.pdf`, 6 pp.) | n/a |
| Initial submission format | PDF accepted; TeX submitted as compiled PDF | `paper/main.pdf` (37 pp., line-numbered review copy), `paper/supplementary.pdf` (14 pp.) | pass |
| Title | no numeric limit; informative | 73 characters, 10 words | pass |

`python paper/check_submission.py` enforces these limits and the NE section order and fails if any drifts.

---

## 3. Display items (all cited in sequence)

| Item | Content | Status |
|---|---|---|
| Fig. 1 | Analytical regime map (no empirical data) | 400 dpi, drawn at printed width (type 6–7 pt) |
| Table 1 | Datasheet-level operating points and movement-energy floors — **analytical, not measured** | generated from committed source constants |
| Fig. 2 | Analytical memory-hierarchy context — **analytical, not measured** | 400 dpi, two panels, type ~5.7–6.0 pt printed |
| Table 2 | Residency comparison across accelerators (measured; now includes two Kaggle T4 two-session rows with mean ± s.d., n=10 windows/session, warm-up and legacy-row footnotes) | per-point values in Supplementary Table 3; T4 policy comparison in Supplementary Table 5 |
| Fig. 3 | Two-tier decoding of a language model (measured; caption now states n=5 runs per policy in BOTH sessions, 95% bootstrap intervals) | 400 dpi |
| Table 3 | Minimal reporting contract | 11 required/optional fields |

Figure legend rules checked: brief title; panels described in sequence; centre values and error bars defined (mean ± s.d.; 95% bootstrap intervals); n given for Fig. 3a (five runs per policy, first session) and explained in Methods for the processor/accelerators; no scale bars applicable; analytical panels explicitly state that no data are measured. Table 1/2/3 legends state what the summary statistics are.

---

## 4. Nature Portfolio Software Submission Checklist (answer sheet)

The NE portal will ask for the Nature Portfolio *Code and Software Submission Checklist* because the analysis code is central to the claims. The filled-in answer text is in `CODE_SOFTWARE_CHECKLIST_GUIDE.md`. Summary:

| Checklist item | Where satisfied |
|---|---|
| Code with version details | Python package `orion` + experiment scripts, tag `ne-review-2026-12-24-r3`, https://github.com/leemgs/orion |
| Small dataset to demo | committed measured records: 98 CPU records, 360 two-tier records, 1,280 T4 GPU-energy windows (2 × 640 raw JSONL records with NVML energy/power samples), per-point accelerator summaries; committed datasheet constants |
| README: system requirements | root `README.md` reviewer-guide item 1 |
| README: installation and install time | item 2 (`pip install numpy scipy matplotlib pytest`; < 2 min) |
| README: demo, expected output and run time | item 3 (`analyze_disk_tier.py` → E1–E5 JSON in ~3 s; `reproduce_regime_map.py` → one line in ~1 s) |
| README: instructions for use/reproduction | item 4: one command per table/figure + `hardware_context.py`, `rb_uncertainty.py`, `threshold_sensitivity.py`, `analyze_gpu_energy.py` |
| Licence | MIT (`LICENSE`) |
| DOI | none yet; repository tag is the review version of record; archive metadata (`CITATION.cff`, `.zenodo.json`, `SHA256SUMS.txt`) is prepared for a one-step Zenodo deposit by the author |
| Pseudocode/function description | Methods (definitions, classifier, bounds, timing, analytical model) and `code/README.md`; executable definitions in `code/orion/ratios.py`, `code/orion/lower_bound.py` |

Additional checks:
- **Pre-registration:** disk-tier protocol, predictions and criteria E1–E5 were committed before measurement (commit order a4027b9 → 5f499b5), as stated in Methods.
- **Simulated path:** `code/experiments/simulated_backend.py` is test-only and is excluded from all evidence.
- **No fabricated values:** every reported number is a rounded output of committed JSON/JSONL or of the explicitly labelled analytical datasheet calculation (`code/results/hardware_context/hardware_tiers.json` + `code/experiments/hardware_context.py`).

---

## 5. Ethics, transparency and declarations

- **Author contributions:** single author; Conceptualization, Formal analysis, Investigation, Methodology, Software, Validation, Visualization, Writing — original draft, Writing — review & editing.
- **Competing interests:** none declared.
- **Funding:** “This research received no specific funding.”
- **LLM/generative AI disclosure:** Methods subsection “Use of AI tools and data provenance” states that Anthropic Claude (Claude Code) and OpenAI Codex were used throughout the project for code, text and analysis; the processor and language-model measurements were executed by an AI assistant in cloud sandbox sessions, the earlier accelerator sweeps were run by the author, and the Tesla T4 energy/policy sessions were executed by an AI assistant through the author's Kaggle account with the released script; raw per-window T4 records and the script SHA-256 are retained, while raw outputs of the earlier accelerator sweeps were not retained; AI tools are not authors and the author is accountable.
- **Data accessibility:** open GitHub repository; raw CPU, disk-tier and T4 GPU-energy JSONL included; legacy accelerator per-point summaries included (raw per-window traces not retained, stated in Data availability/Methods); the analytical hardware-context constants with sources and retrieval date are included.
- **Publishing route:** traditional subscription (₩0 APC); no funder open-access mandate declared.
- **Reporting summary:** not applicable (not a life/clinical/social/ecology study; no solar-cell or lasing claims).
- **Double-anonymized review:** not selected (named manuscript).

---

## 6. Strengthening performed for Nature Electronics (honest accounting)

1. **NE Article restructure:** Introduction (no heading) → six short topical headings → Conclusions → Methods (subheadings) → Data availability → Code availability → References; Abstract rewritten to 149 words with memory-hierarchy framing.
2. **Analytical electronics context (new, clearly labelled):** Section “Memory tiers and the energy floor”, Table 1, Fig. 2, Eq. (6) energy floor, arithmetic-intensity crossover vs FP32 bandwidth ridge points. Grounded in vendor datasheets retrieved 2026-12-24 (NVIDIA H100 SXM, H200 SXM, Jetson AGX Orin 64GB; AMD Instinct MI300X) and published energy values (Horowitz 2014; O'Connor et al. 2017): SRAM 0.16–1.6 pJ/bit, HBM2 3.9 pJ/bit, off-chip DRAM 10–20 pJ/bit, 0.1/0.9 pJ per 32-bit int/FP add. **These are analytical; no new hardware, power or energy measurement was made.**
3. **Electronics literature:** four DOI-verified references added (Horowitz 2014; O'Connor et al. 2017; Sebastian et al. 2020; Le Gallo et al. 2018), bringing the list to 50 within the guideline.
4. **Uncertainty and sensitivity from committed records:** all 14 processor points now listed with mean ± s.d. and 95% bootstrap CI (Supplementary Table 1); cell-level bootstrap of the overlap ratio R_B (1/16 session-1 cell and 0/16 session-2 cells have a 95% interval containing θ_B=1; 15/16 and 16/16 labels stable); Table 2 adds the ratio against the fastest measured point; existing θ_C sensitivity retained.
5. **NE submission documents:** `cover_letter_NE.md` (+ PDF), this checklist, `ne_compliance_report.md`, `abstract_NE.txt`; updated READMEs, `check_submission.py` (NE rules + reference-title check), package builder.
6. **Not changed / not claimed:** no silicon, no chip-only/RAPL/HBM-interface power measurement, no HBM/DRAM device characterisation, no production serving-stack ranking, no archive DOI yet. The legacy accelerator raw traces remain unavailable.
7. **Measured GPU energy and fixed-policy comparison (new, round 2):** preregistered protocol `paper/submission/gpu_energy_protocol.md` committed at `5e28550` before measurement. Two independent Kaggle Tesla T4 sessions (driver 580.178.04; 640 raw per-window JSONL records each; script SHA-256 `8704f00b…`) read the NVML cumulative energy counter (mJ) and `power.draw` (~19 Hz) around every 1 s window with warm-up, and measured: L2-resident (4 MiB) 326.5 GB/s at 21.6 pJ/bit gross vs device-memory (512 MiB) 277.2 GB/s at 30.8 pJ/bit; pinned host→device 12.4 GB/s at 449 pJ/bit vs pageable 4.7 GB/s at 897 pJ/bit; layered probe across R_C (T=2.19 ms resident → 34.7 ms at R_C=0 for pinned sync, 90.1 ms pageable, 32.7 ms pinned overlap) and comp_repeats; step energy 1.73 J → 0.144 J, increment 1.58 J = 25–126× the Eq. 6 floor; additive prediction held within 6.4%; pinned double-buffered overlap matched the ideal 1+min(R_B,1/R_B) within 1.7% for R_B<1 but fell short at R_B=0.6–1.8 (1.30–1.34× vs 1.56–1.86× ideal). Media/honesty: **board-level** NVML telemetry (not chip-only or DRAM-interface), one GPU model, synthetic weights; idle baseline 26.5–38.6 W reported and idle-subtracted values in Supplementary Table 4.
8. **Table/figure statistics (round 2):** Table 2 caption states session count, n=10 windows/point/session, warm-up, s.d. definition and that the Colab/A100/TPU rows are legacy single-session summaries without raw traces; Fig. 3 caption states n=5 runs per policy for both sessions plus 95% bootstrap intervals.
9. **Archive metadata (round 2):** `CITATION.cff`, `.zenodo.json`, `SHA256SUMS.txt` at the repository root; no DOI is fabricated — the author deposits the release tag on Zenodo and pastes the generated DOI.
10. **AIP dry run (round 2):** `python paper/check_aip.py --compile` expands all `\input`s into one TeX file with the 50 `\bibitem`s inlined and compiles it; wired into CI.

---

## 7. Local verification (2026-12-24)

| Check | Result |
|---|---|
| `python -m pytest code/tests -q` | **75 passed, 2 skipped** (adds GPU-energy analysis, JSONL consistency, AIP dry-run tests) |
| `python paper/check_submission.py` | `[Nature Electronics] 6 display items | title 10 words/73 chars | abstract 147 words | main text 3497 words` — passed (17 files) |
| `cd paper && ./run.sh` | `main.pdf` 37 pp., `supplementary.pdf` 14 pp., build exit 0 |
| `python paper/check_build.py --references` | 0 overfull boxes, 0 undefined refs/citations, 50 refs cited and printed, 43/43 DOI/arXiv identifiers registered |
| `python paper/check_aip.py --compile` | single-file TeX with 50 inlined `\bibitem`s compiles |
| Figure raster checks | 400 dpi PNGs; Fig. 1 1959 px, Fig. 2 (new) ~2380 px, Fig. 3 2028 px; max printed width ≤180 mm |

---

## 8. Remaining honest limitations and submission risk

- **Desk-reject risk remains material (reduced).** The contribution now includes real measured board-level GPU energy and a fixed-policy comparison with raw per-window records and two independent sessions, but still no device/circuit/silicon result, no chip-only energy sensor, no production serving stack, and only one GPU model for the energy probe.
- **GPU energy scope:** NVML energy is **board-level** (die + GDDR6 + VRM; idle board power 26.5–38.6 W included in gross figures); it is not a chip-only, HBM-only or DRAM-interface measurement, and host DRAM energy is excluded. Synthetic weights, one T4 model, two sessions on the same cloud runtime.
- **Legacy accelerator evidence:** raw per-window records were not retained for the Colab/A100/TPU sweeps; the fully resident point on A100/TPU remains suspected as a timing artifact (acknowledged; fastest-point ratio provided as a robustness check).
- **Overlap prediction:** failed and did not reproduce in disk decoding; on the T4 it matched the ideal bound for R_B<1 but fell short around R_B≈1 — both reported without averaging.
- **Archive DOI:** not assigned; deposit the tag in Zenodo (`CITATION.cff`, `.zenodo.json`, `SHA256SUMS.txt` ready) and add the DOI before or at acceptance.
- **Portal step:** the corresponding author must confirm the current portal metadata and choose the **subscription (₩0)** route; do **not** select Gold OA (£9,390 / $12,850 / €10,850).

---

## 9. Files to upload (when the author gives the go-ahead)

- `manuscript.pdf` ← `paper/main.pdf`
- `supplementary.pdf` ← `paper/supplementary.pdf`
- `cover_letter_NE.pdf` ← rendered from `paper/submission/cover_letter_NE.md`
- `abstract_NE.txt` ← plain-text abstract (147 words)
- Completed Code and Software Submission Checklist (text from `CODE_SOFTWARE_CHECKLIST_GUIDE.md`)
- Pointer to the repository/tag `ne-review-2026-12-24-r3` (no reviewer login required; public repository)
