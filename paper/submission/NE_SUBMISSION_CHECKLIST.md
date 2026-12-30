# Nature Electronics — Submission Readiness and Software Checklist

**Manuscript:** “Separating memory capacity from data movement in neural network inference”
**Author:** Geunsik Lim (College of Information and Communication Engineering, Sungkyunkwan University, Suwon, South Korea; ORCID 0000-0003-1845-7132; leemgs@g.skku.edu)
**Target:** *Nature Electronics* (ISSN 2520-1131), **Article** (primary research), **traditional subscription route (₩0 APC)**
**Status (2026-12-24, post-round-7):** prepared and verified locally; **NOT submitted on `mts-natelectron.nature.com`** — awaiting the author's review and go-ahead. Round-7 additions: analysis-only clock-aware dynamic-energy law on the 90 committed operating points (in-window SM clock, $\theta^2$ DVFS term: LOMO median/p90/max 4.0/18.4/48.2%, LORO max 48.1%, against 5.8/46.4/131.0% and 131.4% for the Round-6 form; throughput is clock-invariant, fitted $\alpha=0$); two new preregistered T4 kernels — batched KV boundary grid on OPT-1.3B fp16 (10 candidates of 24,576–32,768 tokens: 2 feasible at $B\cdot S=24{,}576$, peak 13.22 GB, 8 CUDA OOM recorded verbatim; synchronous $R_B$ reaches 1.34, so the overlap boundary lies inside a 16 GB board) and a third/fourth model family (SmolLM2-1.7B six-point layout, logits exact, out-of-sample energy median 8.2% / max 37.8% at $\gamma=2$ vs 68.6% at $\gamma=0$; Mistral-7B-v0.3 7.25 B resident anchor, host-pinned offload OOM recorded); three failed attempts with zero records archived; TPU v5e-8 still QUEUED after 6 h (no TPU data); three Round-7 SI tables (Supplementary Tables 28–30) and a two-panel clock-law figure; manuscript 3,482 body words, 150-word abstract, 6 display items, 50 references.
**2026-12-30 hardening after mock review (Orion):** the manuscript was revised point by point against the Nature Electronics mock review of 2026-12-30 (W1–W10). Summary: the design law is rescoped to a single T4 board with cross-device probes (W1); all invalid uncached-decode values were removed and replaced by the corrected cached-decode re-measurement (Table 2 decode row 27.4 ± 0.1 ms resident, 8.3× at f=0.5; OPT-6.7B 90.5 ms / 6.04 J; phase ratio 31.4×) (W2); design-decision framing and scope wording added (W3); f* agreement reframed as an internal consistency check and the held-out R_B error given (W4); full error tails and the post hoc status of the θ² clock term stated (W5); sign test P = 6×10⁻⁵, error bars and session-count caveats added (W6); cover letter shortened to one page with the full Nature Machine Intelligence history and corrected AI-use statement (W7, W10); main-text Round/Z2 jargon removed and numeric density reduced (W8); f* sign, Roofline expression, DRAM 20–40 pJ/bit (1.3–2.6 nJ/64-bit; Table 1 recomputed) and MI300X wording corrected (W9); three weakly relevant references replaced by verified HBM3E and CXL references. Full record: `hardening_audit_2026-12-30.md`.
**Version of record for review:** repository `https://github.com/leemgs/orion`, tag `ne-review-2026-12-24-r7` (the commit the tag points to is the submitted version).

---

## 1. Prior submission history (to disclose in the cover letter / portal)

| Journal | ID | Outcome | Date |
|---|---|---|---|
| Nature Machine Intelligence | `NATMACHINTELL-A26073965` ("Hierarchical memory orchestration in AI inference exhibits intrinsic regime-dependent limits") | editorial desk rejection, no external review (broad readership) — verified in Gmail, message of 2026-07-20 | 2026-07-20 |
| Nature Communications | `NCOMMS-26-105117` | withdrawn by the author | 2026-12-17 |
| Nature Computational Science | `NATCOMPUTSCI-26-5657` | editorial desk rejection, no external review (insufficient advance / broad readership) | 2026-12-24 06:07 KST |

No related manuscript is under consideration or in press elsewhere. A draft presubmission enquiry to Nature (prepared before 2026-12-13) was never sent; no email record exists. (A separate Nature Machine Intelligence submission, `NATMACHINTELL-A26127729`, is a different manuscript, "Situation engineering: separating evidence applicability from availability in AI systems", and is not related to this work.) The prior history, subscription choice and no-dual-submission statement are in `cover_letter_NE.md`.

---

## 2. Format compliance (verified 2026-12-24 against nature.com/natelectron)

| Requirement | NE Article guideline | This manuscript | Status |
|---|---|---|---|
| Main text | typically up to 3,500 words (excl. abstract, Methods, references, legends) | **3,482 words** | pass |
| Abstract | approximately 150 words, unreferenced | **150 words**, no citations | pass |
| Display items | up to 6 figures and/or tables | **6**: Fig. 1, Table 1, Fig. 2, Table 2, Fig. 3, Table 3 | pass |
| Structure | Introduction (without heading) → a few short topical headings → Conclusions → Methods (subheadings) | Introduction (no heading) → 6 short topical headings → Conclusions (no subheadings) → Methods (9 subsections) | pass |
| References | typically up to 50; titles required for Articles; numbered sequentially | **50** entries, all with titles, sequential `unsrtnat`; DOI/arXiv ids registry-checked (43/43 registered) | pass |
| Website URLs | parenthetical in main text, not reference list | IEA and Epoch AI URLs moved to the Introduction; doi.org/arXiv identifiers remain as reference identifiers | pass |
| Data availability | standalone, after Methods | `section/080_data_availability.tex` | pass |
| Code availability | standalone, after Data availability, before references | `section/085_code_availability.tex` | pass |
| Extended Data | optional (≤10) | none used; derivations/tables in standalone SI (`supplementary.pdf`, 6 pp.) | n/a |
| Initial submission format | PDF accepted; TeX submitted as compiled PDF | `paper/main.pdf` (49 pp. on the 2026-12-30 Tectonic rebuild, line-numbered review copy), `paper/supplementary.pdf` (31 pp.) | pass |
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
| Code with version details | Python package `orion` + experiment scripts, tag `ne-review-2026-12-24-r7`, https://github.com/leemgs/orion |
| Small dataset to demo | committed measured records: 98 CPU records, 360 two-tier records, 1,280 T4 GPU-energy windows (2 × 640 raw JSONL records with NVML energy/power samples), Round-3 1,020, Round-4 416, Round-5 516, Round-6 corrected 652 (first Round-6 session 386 archived, uncached decode path), and Round-7 120 raw per-window records (40 batched KV-boundary, 80 third/fourth-family; three failed attempts archived with 0 records), per-point accelerator summaries; committed datasheet constants |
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
- **LLM/generative AI disclosure:** Methods subsection “Use of AI tools and data provenance” states that Anthropic Claude (through Claude Code and, earlier in the project, the claude.ai chat interface for text revision and reference-list checking) and OpenAI Codex were used throughout the project for code, text and analysis; the processor and language-model measurements were executed by an AI assistant in cloud sandbox sessions, the earlier accelerator sweeps were run by the author, and the Tesla T4 energy/policy sessions were executed by an AI assistant through the author's Kaggle account with the released script; raw per-window T4 records and the script SHA-256 are retained, while raw outputs of the earlier accelerator sweeps were not retained; AI tools are not authors and the author is accountable.
- **Data accessibility:** open GitHub repository; raw CPU, disk-tier and T4 GPU-energy JSONL included; legacy accelerator per-point summaries included (raw per-window traces not retained, stated in Data availability/Methods); the analytical hardware-context constants with sources and retrieval date are included.
- **Publishing route:** traditional subscription (₩0 APC); no funder open-access mandate declared.
- **Reporting summary:** not applicable (not a life/clinical/social/ecology study; no solar-cell or lasing claims).
- **Double-anonymized review:** not selected (named manuscript).

---

## 6. Strengthening performed for Nature Electronics (honest accounting)

1. **NE Article restructure:** Introduction (no heading) → six short topical headings → Conclusions → Methods (subheadings) → Data availability → Code availability → References; Abstract rewritten to 149 words with memory-hierarchy framing.
2. **Analytical electronics context (new, clearly labelled):** Section “Memory tiers and the energy floor”, Table 1, Fig. 2, Eq. (6) energy floor, arithmetic-intensity crossover vs FP32 bandwidth ridge points. Grounded in vendor datasheets retrieved 2026-12-24 (NVIDIA H100 SXM, H200 SXM, Jetson AGX Orin 64GB; AMD Instinct MI300X) and published energy values (Horowitz 2014; O'Connor et al. 2017): SRAM 0.16–1.6 pJ/bit, HBM2 3.9 pJ/bit, off-chip DRAM 20–40 pJ/bit (1.3–2.6 nJ per 64-bit access; Table 1 recomputed), 0.1/0.9 pJ per 32-bit int/FP add. **These are analytical; no new hardware, power or energy measurement was made.**
3. **Electronics literature:** four DOI-verified references added (Horowitz 2014; O'Connor et al. 2017; Sebastian et al. 2020; Le Gallo et al. 2018), bringing the list to 50 within the guideline.
4. **Uncertainty and sensitivity from committed records:** all 14 processor points now listed with mean ± s.d. and 95% bootstrap CI (Supplementary Table 1); cell-level bootstrap of the overlap ratio R_B (1/16 session-1 cell and 0/16 session-2 cells have a 95% interval containing θ_B=1; 15/16 and 16/16 labels stable); Table 2 adds the ratio against the fastest measured point; existing θ_C sensitivity retained.
5. **NE submission documents:** `cover_letter_NE.md` (+ PDF), this checklist, `ne_compliance_report.md`, `abstract_NE.txt`; updated READMEs, `check_submission.py` (NE rules + reference-title check), package builder.
6. **Not changed / not claimed:** no silicon, no chip-only/RAPL/HBM-interface power measurement, no HBM/DRAM device characterisation, no production serving-stack ranking, no archive DOI yet. The legacy accelerator raw traces remain unavailable.
7. **Measured GPU energy and fixed-policy comparison (new, round 2):** preregistered protocol `paper/submission/gpu_energy_protocol.md` committed at `5e28550` before measurement. Two independent Kaggle Tesla T4 sessions (driver 580.178.04; 640 raw per-window JSONL records each; script SHA-256 `8704f00b…`) read the NVML cumulative energy counter (mJ) and `power.draw` (~19 Hz) around every 1 s window with warm-up, and measured: L2-resident (4 MiB) 326.5 GB/s at 21.6 pJ/bit gross vs device-memory (512 MiB) 277.2 GB/s at 30.8 pJ/bit; pinned host→device 12.4 GB/s at 449 pJ/bit vs pageable 4.7 GB/s at 897 pJ/bit; layered probe across R_C (T=2.19 ms resident → 34.7 ms at R_C=0 for pinned sync, 90.1 ms pageable, 32.7 ms pinned overlap) and comp_repeats; step energy 1.73 J → 0.144 J, increment 1.58 J = 25–126× the Eq. 6 floor; additive prediction held within 6.4%; pinned double-buffered overlap matched the ideal 1+min(R_B,1/R_B) within 1.7% for R_B<1 but fell short at R_B=0.6–1.8 (1.30–1.34× vs 1.56–1.86× ideal). Media/honesty: **board-level** NVML telemetry (not chip-only or DRAM-interface), one GPU model, synthetic weights; idle baseline 26.5–38.6 W reported and idle-subtracted values in Supplementary Table 4.
8. **Table/figure statistics (round 2):** Table 2 caption states session count, n=10 windows/point/session, warm-up, s.d. definition and that the Colab/A100/TPU rows are legacy single-session summaries without raw traces; Fig. 3 caption states n=5 runs per policy for both sessions plus 95% bootstrap intervals.
9. **Archive metadata (round 2):** `CITATION.cff`, `.zenodo.json`, `SHA256SUMS.txt` at the repository root; no DOI is fabricated — the author deposits the release tag on Zenodo and pastes the generated DOI.
10. **AIP dry run (round 2):** `python paper/check_aip.py --compile` expands all `\input`s into one TeX file with the 50 `\bibitem`s inlined and compiles it; wired into CI.
11. **Round-4 design-lever measurements (new, round 4):** preregistered protocol `paper/submission/gpu_energy_r4_protocol.md` committed at `ead186c` before measurement. One Kaggle T4×2 session (`geunsiklim/orion-r4-t4`, 416 raw per-window records, script SHA-256 `046aa946…`): GPU0→GPU1 copy 9.9 GB/s / 942.6 pJ/bit gross vs pinned host→GPU 12.3 GB/s / 410.4 pJ/bit; OPT-350M dual-package shard (activation only, 144× fewer bytes) 83.7 ms vs 136.5 ms host pinned sync and 108.7 ms resident, but 9.79 J vs 9.22 J and 7.37 J step energy (predicted energy saving did not appear; reported); precision scaling fp32 1209 MB / 112.0 ms → fp16 605 MB / 21.7 ms (max |Δlogit| 0.0316) → weight-only int8 304 MB / 139.9 ms (max |Δ| 0.457), fixed-512 MiB-budget residency 0.44 → 0.89 → 1.00, offloaded $R_B$ 2.20 → 0.63; OPT-1.3B resident prefill 445.6 ms (0.87 ms/token) vs decode 22.3 ms and 1.45 J/token (25.6×), offloaded decode $R_B$ 0.12–0.24 all < 1 (sync 9.8× resident, overlap 1.11×), exact logits; power limit not modifiable (recorded verbatim), throttle active in every window, energy/token varied 1.51×; datasheet design map: 70B on 80 GB needs 828 GB/s (prefill) but 423,857 GB/s (decode) for $R_B=1$. No silicon fabricated; design map labelled analytical projection.

---

## 7. Local verification (2026-12-24)

| Check | Result |
|---|---|
12. **Round-5 strengthening (new, round 5):** preregistered protocol `paper/submission/gpu_energy_r5_protocol.md` committed at `6b94da8` before measurement (amendments `4d03654`, `af6d8cf`, `d8a28c5`); sentence-by-sentence audit of the Round-4 review in `paper/submission/gpu_energy_r5_significance_audit.md`. One Kaggle T4×2 session (`geunsiklim/orion-r5-t4`, 516 raw per-window records, script SHA-256 `178156ac…`): host Xeon DRAM copy 10.8 GB/s, OPT-350M CPU prefill 1870.5 ms and decode 151.7 ms/token (no host RAPL, CPU energy not reported); OPT-6.7B fp16 resident prefill 423.1 ms / 0.054 J/token, decode 189.5 ms / 11.28 J/token, half host-pinned prefill 832.7 ms at $R_B=0.76$ (X6 projection error compute −75%, transfer −5%, $R_B$ −74%; corrected 70B H100 thresholds 209 GB/s prefill, 106,758 GB/s decode); OPT-2.7B resident prefill 175.6 ms, offloaded 304.0 ms at $R_B=0.72$; OPT-1.3B fp16 prefill 89.7 ms; decode capacity-limited points 16.1× resident; batch B=1→8 lifts $R_B$ 2.63→16.91; KV S=128→2048 leaves step time within 1.004×; idle floor 32.4 W/board with crossover law ($s^*=2.34$ vs measured 1.30, energy ratio predicted within −5.3%); boundary table of measured links vs HBM2 3.9 pJ/bit (host pinned 71.1/410 pJ/bit). TPU v5e-8 capability kernel queued without allocation (>1 h); no silicon fabricated.

13. **Round-6 strengthening (new, round 6):** protocol `paper/submission/gpu_energy_r6_protocol.md` (with the post-session correction/amendment recording that the first session's decode steps ran without a KV cache — `transformers` 5.20.2 accepts and ignores `cache=` — and the re-registered corrected session); audit `paper/submission/gpu_energy_r6_audit.md`; corrected session `r6b_t4` (652 records; script SHA-256 `57ff50ee…`): Z2 batched KV decode grid (OPT-1.3B fp16; resident 14.2→64.4 ms, sync 111.0→157.9 ms, R_B 0.16→0.94, energy/token 1.41→0.27 J, `(16,2048)` OOM recorded, logits exact at 180 windows; position ids clamped past OPT max_position_embeddings, recorded); Z3a Qwen2.5-1.5B (12.5 TFLOPS prefill, κ 0.193, KV 28,672 B/token = 6.9× smaller than OPT, transfer predicted within 0.45%); Z3b repeat (idle 28.5 W vs 32.4 W; prefill spread median 3.7%/max 17.0%, energy 5.4%/15.7%); Z3C corrected Round-5 decode blocks (OPT-1.3B fp32 decode grid; OPT-350M KV sweep 14.9→19.6 ms ×1.32, Round-5 flat claim withdrawn); Z1 design law (A_fp16 12.7 TFLOPS, A_fp32 2.9 TFLOPS, ψ 0.40, e_flop 1.50/10.1 pJ, e_mem 80.1 pJ/bit; energy LOMO median 5.8% max 131%, prefill T_comp 7.6% max 93.9%, sync step 8.4% max 50.6%, compute all-phases 27.3%; boundary f* 59/59; crossover s* 2.63 vs measured 1.30, error −7.6%). TPU v5e-8 still blocked by the queued Round-5 TPU kernel (single batch-TPU slot); no silicon fabricated.

14. **Round-7 strengthening (new, round 7):** protocol `paper/submission/gpu_energy_r7_protocol.md` committed at `d2c0b04` before measurement, with three dated amendments written before each re-run (`4842070` offload-OOM handling, batch-extended candidates, separate kernel per block; `6a1793a` 128-token chunked-prefill cache construction with recorded chunked/full check; `590c770` `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`); failed attempts archived (`run_info_r7_t4_attempt1.json`, `run_info_r7_z2b_attempt2.json`, `run_info_r7_z2b_attempt3.json`, all 0 records). Sessions: `r7_z2b` (`geunsiklim/orion-r7-z2b`, 40 records; script SHA-256 `a722064c…`) and `r7_z3d` (`geunsiklim/orion-r7-z3d`, 80 records; same script SHA-256). Analysis `code/experiments/analyze_gpu_energy_r7.py` reuses the committed Round-4–6 raw JSONL (window clock/power/throttle series). Results: (i) clock-aware dynamic energy (in-window mean SM clock 362–1590 MHz, $\theta^2$) lowers LOMO energy error to 4.0/18.4/48.2% (med/p90/max) and LORO max to 48.1%, with no temperature correlation (Spearman 0.03); throughput is clock-invariant (fitted $\alpha=0.0$ for fp16 and fp32; the clock-scaled $\alpha=1$ variant degrades LOMO median to 85.3%); power-series check: median 8.1% (Pearson 0.992, n=90); (ii) batched KV boundary: (16,1536) and (12,2048) feasible at $B\cdot S=24{,}576$ (KV 2.00× weights, peak 13.22 GB, $R_B=1.34$, logits exact), 8 further candidates OOM by 24–118 MiB with the CUDA message recorded; (iii) SmolLM2-1.7B (1.71 B, 24 layers, 32 KV heads of 64; MHA so KV/token equals OPT-1.3B, $(B\cdot S)^*=16{,}385$): 16.3 TFLOPS prefill ($\kappa=0.250$), transfer time within −3.9%, six points, logits exact; out of sample (fitted on OPT + Qwen2.5 only) $T_{\mathrm{comp}}$ median 33.2% (max 42.6%), step energy median 8.2% (max 37.8%) at $\gamma=2$ vs 7.8% (max 68.6%) at $\gamma=0$, $R_B$ max 48.4%; Mistral-7B-v0.3 (7.25 B, 32 layers, 8 KV heads of 128, GQA, KV 1.5× smaller than OPT, $(B\cdot S)^*=106{,}500$) resident only (host-pinned offload OOM on 14.56 GiB recorded): 16.2 TFLOPS ($\kappa=0.249$), 73.1 ms/token, 4.92 J; out-of-sample clock-aware energy median 10.7% (max 19.2%) vs 123.9% for $\gamma=0$; (iv) TPU v5e-8 kernel still QUEUED after 6 h with no UI cancel control — no TPU data.

| `python -m pytest code/tests -q` | **117 passed, 2 skipped** (adds Round-7 analysis tests: probe hash for both sessions, archived zero-record attempts, clock-aware law, Z2B boundary grid, Z3D families and out-of-sample test, extended law, committed-summary equality, LaTeX macro-name hygiene) |
| `python paper/check_submission.py` | `[Nature Electronics] 6 display items | title 10 words/73 chars | abstract 150 words | main text 3499 words` — passed (17 files) |
| `cd paper && ./run.sh` | `main.pdf` 48 pp., `supplementary.pdf` 31 pp., build exit 0 |
| `python paper/check_build.py --references` | 0 overfull boxes, 0 undefined refs/citations, 50 refs cited and printed, 43/43 DOI/arXiv identifiers registered |
| `python paper/check_aip.py --compile` | single-file TeX with 50 inlined `\bibitem`s compiles |
| Figure raster checks | 400 dpi PNGs; Fig. 1 1959 px, Fig. 2 ~2380 px, Fig. 3 2028 px; Supplementary clock-law figure `paper/figures/orion_clock_law.png` (2 panels); max printed width ≤180 mm |

---

## 8. Remaining honest limitations and submission risk

- **Desk-reject risk remains material (reduced).** The contribution now includes measured board-level GPU energy on two T4 boards, interconnect, a second-package shard, precision scaling, a released 1.3-billion-parameter checkpoint in prefill and decode, and a board power sweep, but still no fabricated device/circuit/interposer/silicon, no HBM2 device, no chip-only energy sensor and no production serving stack; the interconnect design map is an analytical datasheet projection.
- **GPU energy scope:** NVML energy is **board-level** (die + GDDR6 + VRM; idle board power ~28–39 W included in gross figures); it is not a chip-only, HBM-only or DRAM-interface measurement, and host DRAM energy is excluded. The power limit could not be changed in the container (recorded), and the decode grid has no point below θ_C = 0.5; the fp16 prefill point was measured only at f = 0.5. Synthetic weights, one T4 model, sessions on the same cloud runtime.
- **Legacy accelerator evidence:** raw per-window records were not retained for the Colab/A100/TPU sweeps; the fully resident point on A100/TPU remains suspected as a timing artifact (acknowledged; fastest-point ratio provided as a robustness check).
- **Overlap prediction:** failed and did not reproduce in disk decoding; on the T4 it matched the ideal bound for R_B<1 but fell short around R_B≈1 — both reported without averaging.
- **Round-7 limits kept honest:** the clock-aware law is an analysis of already-committed Round-4–6 records (no new clock sweep); its 90th-percentile tail is 18.4% but the worst point is still 48.2% (resident decode at θ=0.23); the stream term does not scale with clock (β=1 degrades the maximum to 539%); the fitted throughput exponent is 0 (the board is power-capped). The batched KV grid reached $B\cdot S=24{,}576$ (R_B=1.34); the 8 larger candidates OOM'd by 24–118 MiB and were not forced (no memory hacks beyond `expandable_segments`). Mistral-7B-v0.3 was measured resident only (host-pinned offload could not be allocated on the 14.56 GiB board; OOM recorded). The 128-token chunked-prefill cache construction differs from a full prefill by max |Δlogit| = 3.1×10⁻² on a (2,512) probe; per-point logit checks are exact because they use a reference decoded from the same cache. The out-of-sample $T_{\mathrm{comp}}$ error of the third family (33.2%) shows that the fp16 throughput constant $A_{\mathrm{fp16}}$ is not universal across kernels/families. No TPU/A100/HBM2 data exist (TPU v5e-8 still queued).
- **Archive DOI:** not assigned; deposit the tag in Zenodo (`CITATION.cff`, `.zenodo.json`, `SHA256SUMS.txt` ready) and add the DOI before or at acceptance.
- **Portal step:** the corresponding author must confirm the current portal metadata and choose the **subscription (₩0)** route; do **not** select Gold OA (£9,390 / $12,850 / €10,850).

---

## 9. Files to upload (when the author gives the go-ahead)

- `manuscript.pdf` ← `paper/main.pdf`
- `supplementary.pdf` ← `paper/supplementary.pdf`
- `cover_letter_NE.pdf` ← rendered from `paper/submission/cover_letter_NE.md`
- `abstract_NE.txt` ← plain-text abstract (150 words)
- Completed Code and Software Submission Checklist (text from `CODE_SOFTWARE_CHECKLIST_GUIDE.md`)
- Pointer to the repository/tag `ne-review-2026-12-24-r7` (no reviewer login required; public repository)
- Portal input guide: `portal_submission_guide_NE.md` (copy-paste values; DOI left empty until the author deposits the tag on Zenodo)
