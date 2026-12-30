# Nature Electronics (Orion) — mock-review hardening audit, 2026-12-30

**Source review:** Gmail self-copy "Nature Electronics 모의 심사 결과 (Orion)",
message/thread id `1a2c558fc1988e7b` (from leemgs <leemgs@gmail.com>, 2026-12-30
14:07 KST). Attachments: `Review_NE_Orion_memory-capacity-data-movement.md`
and `.xlsx`. Mock-review scores: Quality of Data 2.5, Support for Conclusions
2.0, Significance 2.0, Clarity 2.5, Analytical Rigor 3.5, Overall 2.5
(revise before submission); Desk Reject risk high.

- **Base commit:** `91d0daf6168547bd2a0eb7625bd33175fa726141` (main).
- **Hardening commit:** `43063b12bce02e8a1232fba0f040b1ee146829a5` (this audit and
  `SHA256SUMS.txt` follow in a documentation commit).
- **Rebuilt PDFs (Tectonic 0.15.0/XeTeX locally; pdflatex/CI build unchanged):**
  - `paper/main.pdf` — 49 pages, SHA-256 `87d9dfc0869f3d9e984173e0197cb8a0d402cb1c0d69549a52d08c83717c8f5f`
  - `paper/supplementary.pdf` — 31 pages, SHA-256 `f35aff0f4fad217c108660e6cd89ce3cc8d827baa77b7239ff5fdc798c2a7ec5`
  - `paper/submission/cover_letter_NE.pdf` — 1 page, SHA-256 `6d59be412951a6c80c133732d0613e0b44b64b54c69db3aa181812e441610a06`
- **Automated checks:** `paper/check_submission.py` passes: 6 display items,
  title 10 words/73 chars, abstract 150 words, main text 3,482 words.
  `paper/check_build.py --references` on the rebuilt sources: 0 overfull
  boxes, 0 undefined references, 50 references cited and printed, 43/43
  DOI/arXiv identifiers registered. `pytest code/tests -q`: 113 passed,
  5 skipped (environment lacks torch, a C compiler, Linux sysfs and the build
  artifact `main.bbl`). `paper/check_aip.py` dry run: 2,926 lines, 50 bibitems.

## Weakness-by-weakness accounting

### W1 (fatal) — "cross-architecture design law" overclaim
- Rescoped throughout to **a design law measured on one Tesla T4 board with
  cross-device residency probes**: abstract (`006_abstract_nature.tex`),
  Introduction contribution 3 and closing scope sentence, section heading
  "A design law measured on one board", Figure 1 caption, Conclusions, Methods
  Sessions 6–7 headings and the Session-7 out-of-sample statement, README,
  paper README, cover letter.
- Does **not** claim cross-architecture validation: the text now states that
  the constants are fitted and validated on one T4 board (driver 580.178.04,
  70 W cap) and that other accelerators probe only the residency direction.
- New measurements on HBM/A100/H100 were not performed (no hardware access);
  this remains a genuine scope limit, disclosed in abstract, main text,
  Conclusions and cover letter.

### W2 (fatal) — invalid uncached-decode values remained in the main text/Table 2
- `export_paper_results.py`: the OPT-1.3B decode row of Table 2 is now built
  from the corrected cached-decode records (`code/results/gpu_energy_r6/records_r6b_t4.jsonl`,
  experiment `gap_decode`, cache-length verified to grow): **27.4 ± 0.1 ms
  resident, 227.4 ± 0.0 ms synchronous f=0.5, 8.3×** (was 22.3/218.5, 9.8×).
  The prefill row stays (prefill does not use a cache) and is labelled.
- Main text: OPT-6.7B decode now uses corrected 90.5 ms / 6.04 J (was 189.5 ms /
  11.282 J); OPT-1.3B phase ratio is generated as
  `GpuRSixCorrGapPhaseRatio = 31.4×` (was 25.6×) and the prefill per-token
  value is generated (`0.87 ms`). `GpuRFourPhaseTimeRatio` and
  `GpuRFiveSixSevenDecode*` are no longer cited anywhere in the manuscript.
- Repeat-session sentence is now explicit: prefill pairs median 3.7% / max
  17.0%; decode pairs median 1.4% / max 52.2%, explicitly identified as the
  uncached-vs-cached path change (OPT-6.7B resident decode −52.2%), not a
  hardware spread.
- SI: Session-4 and Session-5 decode tables are labelled archived uncached
  records and superseded; the Session-6 subsection gives the corrected
  27.4 ms / 4.6–15.6× / R_B 0.073–0.296 values.
- Cover letter carries no legacy decode numbers.

### W3 (high) — scope: no device/circuit/package measurement
- Introduction now adds the concrete design decision the coordinate answers:
  R_C < 0.5 → capacity/compression; R_C ≥ 0.5 with R_B < 1 → required link
  bandwidth B* = D/T_comp, comparable with a package's sustained bandwidth.
- "Memory tiers and the energy floor" adds the worked design contrast: for a
  70-billion-parameter fp16 model on H100, B* = 209 GB/s (prefill) but
  106,758 GB/s (decode), a corrected projection — the reason residency, not
  link bandwidth, binds in decode.
- Analytical values remain explicitly labelled analytical; the text states
  once more that no device, circuit, package or HBM interface was fabricated or
  measured. No new device/circuit measurements were possible; this limit is
  listed as unresolved for the author.

### W4 (high) — near-definitional boundary validation
- Main text now states explicitly that the 59/59 f* agreement is an **internal
  consistency check**, because f* uses the same separately timed T_comp (and a
  B_slow measured in another session); the independent-prediction figure is
  given instead: with T_comp predicted from the held-out law, R_B is reproduced
  within median 26.3% (max 102.4%).
- (B·S)* is described as a closed-form crossover of two checkpoint-configuration
  terms; the smooth observed rise (median 13.9%, max 25.8%) is explicitly
  called a gradual crossover, not a sharp transition.
- Figure 1b annotation says "classification 59/59 agree" and the caption calls
  it a consistency check.

### W5 (high) — error tails and post hoc θ² term
- Main text reports median/P90/maximum of LOMO energy (5.8/46.4/131.0%),
  prefill compute maximum (93.9%, identified as held-out OPT-6.7B, which runs
  faster than the fitted throughput), LORO/regime-out (7.7% energy, 32.0%
  compute), and names the worst energy point (OPT-1.3B resident decode,
  dominated by the idle term).
- The θ² SM-clock term is labelled **exploratory post hoc**: selected after
  inspecting the residuals of the same 90-point fit, evaluated on the same 90
  points, not validated on new data (main text, Conclusions, Methods Session 7,
  Figure 1 caption). Methods now also records that it is a post hoc model
  refinement.
- Figure 1a adds 1 s.d. error bars from the n=10 windows and prints LOMO max.

### W6 (medium) — statistical rigour / error bars
- Figure 1a and 1c now carry 1 s.d. error bars across the n=10 timing windows
  (sd pulled from the per-window records; extended-grid points included in 1c).
- Main text adds the exact two-sided sign test for the residency direction:
  15/15 capacity-limited accelerator points above resident, P = 6×10⁻⁵;
  Methods describes it as an exact descriptive binomial test.
- Text and Methods state explicitly that between-session variance is the
  largest uncertainty but only 1–2 independent sessions exist per configuration
  (session spread reported separately); no population-level significance
  claim. New sessions were not available.

### W7 (medium) — prior submission and AI-use disclosure
- Verified in Gmail and added the missing Nature Machine Intelligence history:
  `NATMACHINTELL-A26073965`, "Hierarchical memory orchestration in AI inference
  exhibits intrinsic regime-dependent limits", decision e-mail 2026-07-20
  (editorial desk rejection without external review). Cover letter and
  checklist now disclose NMI, Nature Communications (NCOMMS-26-105117,
  withdrawn 2026-12-17) and Nature Computational Science
  (NATCOMPUTSCI-26-5657, declined 2026-12-24).
- Presubmission enquiry: repository draft states it was never sent and Gmail
  contains no enquiry record; cover letter states no presubmission enquiry was
  sent. The unrelated Dec-2026 NMI submission `NATMACHINTELL-A26127729`
  ("Situation engineering") belongs to another manuscript and is not disclosed
  as prior history of this work; noted in the checklist.
- AI use in Methods now reads: Anthropic Claude through Claude Code **and,
  earlier, the claude.ai chat interface (text revision and reference-list
  checking)**, and OpenAI Codex; "No other AI tools were used." Mirrored in the
  cover letter and checklist.

### W8 (medium) — readability, jargon, SI dependence
- Main text: all "Round-4/5/6/7", "Z2", "Z3", "r6b" jargon removed; descriptive
  wording ("sessions 4–6", "the batched grid", "the repeat session") used.
  The numerical density was reduced (some intermediate numbers moved out),
  and the section now reads as outcome-first paragraphs. Table 2 caption
  compresses table references to "Supplementary Tables 6–30".
- Methods subsection headings renamed from "Round-N measurements: …" to
  "Session 3–7: …" (same in SI headings); Figures 1/2 use session wording.
- Display-item swap (replacing Table 1 or Fig. 2 with a measured display) was
  not done: the analytical electronics context remains Fig. 2 + Table 1 and is
  clearly labelled analytical; the measured content is Fig. 1, Table 2, Fig. 3.
  Recorded as not done.

### W9 (low) — technical slips (all corrected)
- f* sign: now "for f<f* the transfer can hide behind computation (R_B>1),
  whereas for f>f* the transfer exceeds computation (R_B<1) and is exposed".
- Roofline: now min(F_peak, I·B_peak) with symbols defined.
- DRAM range: 20–40 pJ/bit (Horowitz 2014: 1.3–2.6 nJ per 64-bit access; the
  text also says "over 20 pJ/bit today"). Checked live against the ISSCC 2014
  text/slides (pages.cs.wisc.edu/~markhill/restricted/isscc2014_horowitz_power_scaling.pdf,
  DOI 10.1109/ISSCC.2014.6757323). `hardware_tiers.json` updated and all
  dependent summaries/tables/figures regenerated: Table 1 off-chip DRAM floor
  22.4–44.8 J, ratios 178–3200, crossover 2.8–50 FLOP/byte; Fig. 2 label
  "Off-chip DRAM (20-40 pJ/bit)". Historical preregistered protocol documents
  were left unchanged as records; the correction is documented here.
- MI300X R_C = 1.37 is now "fits … with 192 GB HBM3 (R_C=1.37) with weights
  only" instead of "nearly fills".
- Fig. 1c annotation now states R_B 0.16–1.34 and "1 reached at 24,576" (the
  earlier "does not reach 1" conflicted with the extended grid); extended-grid
  points are plotted as stars.
- Fig. 1 width is now 7.0 in at 300 dpi = 2,100 px = 177.8 mm (< 180 mm limit).

### W10 (low) — cover letter
- `cover_letter_NE.md` rewritten to ~1 page (521 words, rendered 1 page,
  reportlab layout tightened in `build_package.py`): problem → three
  contributions → measured evidence/limits → full prior history → declarations.
  Literal LaTeX math replaced with plain notation so the PDF is clean.

## References
- Removed: `long2025survey` (network-ops LLM survey), `he2023cpu` (IIoT
  offloading), `luo2025toward` (multi-LLM edge) — weakly relevant to the NE
  readership.
- Added and verified via Crossref (DOI handles registered in `check_build.py
  --references`, 43/43):
  - `lee2024hbm3e` — Lee et al., "A 48GB 16-High 1280GB/s HBM3E DRAM…",
    ISSCC 2024, pp. 238–240, DOI 10.1109/ISSCC49657.2024.10454440.
  - `maruf2023tpp` — Al Maruf et al., "TPP: Transparent Page Placement for
    CXL-Enabled Tiered-Memory", ASPLOS 2023, pp. 742–755,
    DOI 10.1145/3582016.3582063.
  - `li2023pond` — Li et al., "Pond: CXL-Based Memory Pooling Systems for
    Cloud Platforms", ASPLOS 2023, pp. 574–587, DOI 10.1145/3575693.3578835.
- Reference count stays at 50 (bib entries 50; cited/printed 50).

## Items that remain unresolved (need author or new measurements)
1. New hardware evidence (HBM-equipped GPU, second vendor accelerator, chip/rail
   power, ≥3 independent sessions per point) was not available; W1/W3/W6 are
   addressed by honest scope/limitation wording, not by new data.
2. Kaggle kernels remain private to the author's account (stated in Data
   availability; scripts/run-info/raw records are released).
3. Archive DOI is still not assigned (Zenodo metadata present, not deposited).
4. Author should confirm the submission-history list is complete beyond NMI
   2026-07 and the two 2026-12 submissions; no other relevant submission was
   found in Gmail or repository records.
5. Historical protocol documents (`paper/submission/gpu_energy_*_protocol.md`)
   still quote the original Horowitz reading "10–20 pJ/bit"; they are
   preregistration records and were intentionally not rewritten. The current
   analysis and manuscript use 20–40 pJ/bit per 64-bit access.

## Postscript — 2026-12-31: W8 display upgrade and remaining ethical hardening

- **W8 display-item upgrade (completed without new measurements):** Table 1 now
  has a clearly separated measured anchor row for the Tesla T4 GDDR6 board
  (capacity 16.1 GB from NVML; 277.2 GB/s streaming read at 30.8 pJ/bit board
  gross, 16.2 pJ/bit incremental, n=20 windows; 18.1–34.5 J per
  70-billion-parameter fp16 pass), and Fig. 2 overlays the measured board on the
  analytical context: the T4 16.1 GB line with measured resident checkpoints
  (OPT-2.7B, OPT-6.7B, Mistral-7B; panel a) and measured stream, pinned-host
  (410 pJ/bit, 460 J) and PCIe peer-copy (943 pJ/bit, 1,056 J) diamonds on the
  same 70B-pass energy axis (panel b). Analytical bars/lines stay labelled
  analytical; the measured stream anchor (30.8 pJ/bit) falls inside the
  published 20–40 pJ/bit DRAM range. Display-item count stays 6.
- **ERRATA.md created:** documents the DRAM 10–20 → 20–40 pJ/bit correction
  (Horowitz ISSCC 2014, DOI 10.1109/ISSCC.2014.6757323), the KV-cache
  decode-path correction and the 2026-12-30/31 updates, and states that the
  historical preregistered `gpu_energy_*_protocol.md` files are preserved
  unmodified as records.
- **Diagnostic robustness (committed records only):**
  `code/experiments/robustness_diagnostics.py` →
  `code/results/diagnostics/robustness_diagnostics.json` and Supplementary
  Table 31. Sign-test sensitivity (15/15; leave-one-point-out P = 1.2×10⁻⁴;
  each device alone 5/5, P = 0.0625; Clopper–Pearson 78.2–100%); bootstrap 95%
  intervals of the design-law LOMO error tail (energy median 5.8%,
  5.0–7.1%; P90 46.4%, 22.2–79.7%; 75/90 points within ±30%, all 15 above 30%
  are resident decode points; R_B median 26.3%, 16.5–33.5%; P90 66.3%,
  53.3–95.3%); worst-point decomposition (OPT-1.3B decode resident, B=1,
  S=512: 1.82 J measured vs 4.21 J predicted; idle term 48.6% of measured;
  predicted dynamic 3.55× measured dynamic). The main-text phrase "dominated
  by the idle term" was corrected to "where the idle term is 49% of the
  energy". No new measurement or data point was created.
- **Metadata:** `.zenodo.json` and `CITATION.cff` titles now match the
  manuscript, scope wording "one Tesla T4 board with cross-device residency
  probes", ORCID 0000-0003-1845-7132, MIT licence and aligned keywords;
  READMEs, portal guide and checklist refreshed; DOI remains pending a Zenodo
  deposit (none invented). Version of record for review: tag
  `ne-review-2026-12-31`.
- **Submission history re-verified in Gmail (2026-12-31):** the only prior
  submissions of this work are `NATMACHINTELL-A26073965` (decision 2026-07-20
  EDT), `NCOMMS-26-105117` (withdrawn 2026-12-17) and `NATCOMPUTSCI-26-5657`
  (decision 2026-12-24 KST); other journal decision threads concern unrelated
  papers and are not disclosed as prior history.
