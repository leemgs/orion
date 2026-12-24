# Round-6 sentence-level audit — Round-5 NE review §3.3 (Significance), §3.4 (Clarity) and §6 (remaining honest limits)

- **Source review**: `downloads/2026-12-24-NE-orion/NE-review-round5-orion.md`
  (Round-5 scores: 3.1 = 4.5, 3.2 = 4.5, **3.3 = 4.0**, **3.4 = 4.0**, 3.5 = 4.5, 3.6 = 4.5; overall 4.3).
- **Why this file exists**: the user asked (2026-12-24) to *break the 3.3 Significance and
  3.4 Clarity feedback down sentence by sentence* and to raise the paper's **novelty**
  substantially. Every sentence/fragment of the Round-5 3.3 and 3.4 verdicts, the
  remaining limits of §6, and the Clarity residuals carried from Rounds 1–4 is
  itemised below, mapped to the manuscript sentence it refers to, to a Round-6 action
  and to a concrete verification criterion.
- **Classes**: `[실측가능]` measurable in the same Kaggle runtime (pre-registered
  before measurement in `gpu_energy_r6_protocol.md`); `[분석·재작성]` analysis on
  already committed measured records, or manuscript rewriting; `[HW한계]` not
  measurable here (no silicon, no HBM2 device, no RAPL, etc.) — recorded verbatim;
  `[외부]` outside the assistant's authority (DOI deposit, portal submission).
- **Ethics**: no fabricated number, DOI, device or fabrication claim; failed,
  denied, queued or negative results are written down as measured.

---

## A. §3.3 Significance & Broad Electronics Interest — sentence by sentence

Round-5 3.3 verdict (verbatim source lines, `NE-review-round5-orion.md` §4):

> "§2 감사표 S1–S10 참조. R4의 3대 미흡(제2 아키텍처, 산업 규모 7B, 패키징 경제학) 중
> 2개를 실측으로, 1개를 문헌 경계표로 대응."
> "4.0에서 멈춘 이유: 소자·회로·실리콘/인터포저 제작 결과 없음, HBM2 실측 없음,
> 70B는 교정 투영, 칩 단위 에너지·프로덕션 서빙 스택 없음."
> "NE 전자공학 독자에게 '회로/패키징 설계 레버'로 닿는 실측은 링크·보드 단위까지다."

| # | Verdict fragment (sentence unit) | Manuscript sentence it maps to (R5) | Round-6 novelty action | Class | Verification criterion |
|---|---|---|---|---|---|
| **S1** | "R4의 3대 미흡 중 2개를 실측으로, 1개를 문헌 경계표로 대응" — the response is a *list* of individual compensations, not a *law* | §"A host processor, 6.7-billion-parameter checkpoints and the idle-power floor" (R5 paragraph, ~25 measured numbers in a row) | **Z1**: integrate R2–R6 records into one falsifiable cross-architecture design law with closed-form latency, energy, `R_B=1` boundary `f*`, weight→KV boundary `(B·S)*` and two-package crossover `s*`; report **Leave-One-Model-Out (LOMO)** and **Leave-One-Regime-Out (LORO)** prediction errors (median / max %) | 분석·재작성 | `analyze_gpu_energy_r6.py` writes LOMO/LORO table; every constant fitted on held-out groups only; new main figure panels show predicted vs measured |
| **S2** | "…2개를 실측으로" — measured blocks exist but a reader cannot see which number tests which law | R5 paragraph; SI Tables 16–22 (main text has no measured figure) | **Z1 + Clarity**: replace the purely analytical Fig. 1 by an *integrated measured design-law figure* (predicted-vs-measured parity, phase boundaries, energy–bandwidth boundary, `s*`, batched KV transition) among the 6 display items | 분석·재작성 | new `paper/figures/orion_design_law.png` placed as Fig. 1; 6 display items preserved |
| **S3** | "…1개를 문헌 경계표로 대응" — boundary table is in SI only | SI Table 22; one main-text sentence ("on-package HBM2 sits 18–105× below the measured host path per bit") | **Z1**: the energy–bandwidth boundary becomes a panel of the main figure (measured board/link points + literature HBM2/SRAM + datasheet HBM3e), honesty labels (`measured`/`literature`/`datasheet`) kept in caption | 분석·재작성 | figure caption labels every source class; no measured claim for literature rows |
| **S4** | "소자·회로·실리콘/인터포저 제작 결과 없음" | Conclusions: "No device, circuit, silicon or interposer was fabricated" | `[HW한계]` unchanged. Keep the explicit statement; nothing is claimed as fabrication. The design law gives circuit/packaging readers *targets* (pJ/bit, GB/s, `s*`) rather than a fabricated device | HW한계 | Conclusions sentence retained verbatim; review records the limit |
| **S5** | "HBM2 실측 없음" | Methods: P100 retired; review S8/L1 | **Z4**: one short TPU v5e-8 capability re-check (no long queue wait; not allocated → recorded); HBM2 remains literature-only | 실측가능(TPU) / HW한계(HBM2) | `run_info_r6_t4.json` + TPU kernel record; honest "not allocated" or measured |
| **S6** | "70B는 교정 투영" | "measured-efficiency-corrected 70B H100 thresholds 209 GB/s (prefill) and 106,758 GB/s (decode)" (corrected projection) | **Z3a**: measure a **second model family** (`Qwen/Qwen2.5-1.5B`, GQA/SwiGLU/RMSNorm) and check whether the ~0.25 compute-efficiency coefficient and the projection error transfer across architectures → the 70B corrected projection then rests on two families, not one 6.66B point | 실측가능 | prefill compute efficiency of Qwen vs OPT median; projection-error table; statement stays "projection" |
| **S7** | "칩 단위 에너지 없음" | Conclusions: "no chip-level energy sensors" | `[HW한계]` board-level NVML only; recorded | HW한계 | unchanged |
| **S8** | "프로덕션 서빙 스택 없음" | Conclusions: "no production serving stack, concurrent requests" | **Z2**: batched decode with growing KV cache (`B=1..16`, `S=128..2048`) on OPT-1.3B fp16 — the serving operating point (weight-dominated → KV-dominated) measured directly, including the reachable boundary and an honest statement where `R_B=1` is not reachable on a 16 GB T4 | 실측가능 | Z2 grid records; predicted vs measured step-time growth and KV share; honest boundary verdict |
| **S9** | "NE 전자공학 독자에게 '회로/패키징 설계 레버'로 닿는 실측은 링크·보드 단위까지다" | R5 boundary paragraph; Conclusions "electronics practice" paragraph | **Z1 + Z2**: turn the link/board measurements into *closed-form design levers*: `f* = 1 − T_comp B_slow/W` (offload fraction at which coordination dominates), `(B·S)* = W/kv_per_token` (KV transition), `s* = 2/[1−(γ−1)φ]` (second-package energy crossover), and the per-bit energy boundary — each testable from board/link-level measurements, no silicon needed | 분석·재작성 | boundary classification accuracy over all measured f-grid points (R4/R5/R6); Z2 boundary; s* prediction error; all in new table + figure panel |
| **S10** | "4.0에서 멈춘 이유 … 4.5 아님" | — (score) | The R6 target is 3.3 ≥ 4.5 by closing S1, S2, S6, S8, S9 as above; S4/S5(HBM2)/S7 stay HW limits and are stated so the ceiling is honest | — | review round-6 documents which fragments are closed and which remain HW-limited |

Round-5 §2 S1–S10 residual limits to re-check:

| # | Round-5 S-limit | R6 action | Class |
|---|---|---|---|
| S-L1 | HBM2/HBM3 energies are literature/datasheet | unchanged; caption labels | HW한계 |
| S-L2 | Single T4×2 PCIe topology; `P_idle` 29–34 W state dependent | **Z3b** re-measures idle power and OPT-2.7B/6.7B anchors in a *new session* → session-to-session spread | 실측가능 |
| S-L3 | bf16/int8 slower on T4; no 8-bit large model | unchanged in R6 (time budget); R4 record retained | HW한계 |
| S-L4 | 70B still projection; Qwen2.5-7B didn't fit 16 GB | **Z3a** measures Qwen2.5-1.5B (fits) as second family; 70B stays projection | 실측가능 / HW한계 |
| S-L5 | decode compute projection anchored on one 6.66B point | **Z3a + Z3b**: Qwen 1.5B/3B + OPT 2.7B/6.7B repeat → ≥ 5 measured points for the efficiency coefficient | 실측가능 |
| S-L6 | serving queueing / concurrent requests not measured; KV only S≤2048 batch 1 | **Z2**: batch × context decode grid (batch up to 16); queueing still not measured (honest) | 실측가능 |
| S-L7 | no silicon fabricated | unchanged | HW한계 |

---

## B. §3.4 Clarity, Context & Non-specialist Accessibility — sentence by sentence

Round-5 3.4 verdict (verbatim):

> "본문 3,498단어(≤3,500), 초록 150단어(≤150), 6 표시 항목, 50 참조. R5 문단 1개 추가·기존 문단 압축으로 분량 유지. SI 23쪽."

Rounds 2–5 repeated: "밀도 높음(식·기호·수치 많음) 유지 → 4.0." Baseline: missing
technology context and dense equations/subscripts.

| # | Verdict fragment | Manuscript sentence it maps to (R5) | Round-6 Clarity action | Class | Verification criterion |
|---|---|---|---|---|---|
| **C1** | "본문 3,498단어(≤3,500)" — at the limit, the text was compressed paragraph by paragraph, leaving clipped sentences | whole `025_topical_sections.tex` (dense 40–70-word sentences) | Full rewrite as **one flowing Article**: short topic sentences, one idea per paragraph, plain-language first sentences for every heading | 분석·재작성 | `check_submission.py`: body ≤ 3,500 words; every paragraph ≤ 2 sentences over 45 words (checked in analysis script) |
| **C2** | "초록 150단어" — lists instruments, not the law | Abstract: "Preregistered probes on a host processor, three accelerators, a disk-decoding model, released 350M to 6.7B models, two T4 boards, reduced precision and a power sweep show…" | Rewrite abstract around the *law* and the *boundary predictions*, ≤150 words, unreferenced | 분석·재작성 | `check_submission.py` abstract ≤150 words |
| **C3** | "6 표시 항목" — Fig. 1 contains no empirical data | Fig. 1 "Analytical regime map … contains no empirical data" | **Replace Fig. 1** with the integrated measured design-law figure (Z1–Z3); keep 6 items exactly (Fig. 1, Table 1, Fig. 2, Table 2, Fig. 3, Table 3) | 분석·재작성 | `check_submission.py` reports 6 display items |
| **C4** | "50 참조" | reference list | Keep ≤ 50; new R6 citations only swap into existing budget | 분석·재작성 | `check_build.py --references` 50 references |
| **C5** | "R5 문단 1개 추가·기존 문단 압축으로 분량 유지" — R5 results live only in SI Tables 16–22 | R5 paragraph; SI Tables 16–22 | Put the *three* headline R6 results in the main text (law validation errors, `f*` boundary, batched-KV transition, Qwen efficiency), demote details to SI Tables 23–29 | 분석·재작성 | main-text paragraph per R6 block; SI tables generated |
| **C6** | "밀도 높음(식·기호·수치 많음) 유지" | Eq. (1) definitions (`R_C`, `R_B`), `e_bit` in Eq. energy floor, `s*` in R5 paragraph | First appearance of `R_C`, `R_B`, `e_bit`, `s*`, `f*`, `(B·S)*` gets a one-line non-specialist gloss ("the share of the active data that fits in fast memory", "compute time relative to transfer time", "energy per bit moved", "speed-up at which a second package repays its idle power") | 분석·재작성 | glossary lines present at first use; read-back check of first 3 pages |
| **C7** | Baseline: technology context missing | Table 1 / Fig. 2 (hardware context) | Move the plain-language hierarchy sentence to the opening paragraph; hardware context stays the 2nd display item | 분석·재작성 | paragraph 1 names SRAM/HBM/DRAM/storage with one number each |
| **C8** | "기존 문단 압축" left six topical headings with uneven depth | six `\section*` headings | Re-outline: (1) A two-ratio operating point, (2) A cross-architecture design law, (3) Where the law holds: four probes, (4) Where the boundaries sit: `f*`, `(B·S)*`, `s*`, (5) Electronic-design levers and energy–bandwidth boundary, (6) on-disk decoding failure (honest negative), Conclusions | 분석·재작성 | `check_submission.py` structure findings = 0 |
| **C9** | Numbers lack a non-specialist anchor (J/token, GB/s) | R5 paragraph numbers | Add one anchored sentence: e.g. one token of a 6.7B model costs 11.3 J on one T4 ≈ the energy of a phone battery's 0.3%/token… only if arithmetically safe — otherwise state "J per token, the unit a serving operator pays for" | 분석·재작성 | anchored sentence present, arithmetic verified |
| **C10** | "SI 23쪽" — SI growing | SI | SI adds Z1–Z3 tables; add a short "how to read this SI" index | 분석·재작성 | SI builds; no overfull |

---

## C. §6 Remaining honest limits (10 items) — R5 → R6

| # | R5 §6 limit | R6 action | Status after R6 | Class |
|---|---|---|---|---|
| **N1** | HBM2 accelerator not measured (P100 retired; TPU v5e-8 queued) | Z4 TPU v5e-8 quick re-check only; record verbatim | HBM2 open (HW), TPU result recorded | HW한계 / 실측 |
| **N2** | No host CPU energy (no RAPL) | unchanged; re-probe of RAPL presence in C0 | open (HW) | HW한계 |
| **N3** | Board-level NVML only; power cap not modifiable | unchanged; re-attempt recorded | open (HW) | HW한계 |
| **N4** | Measured model upper limit 6.66B; 70B corrected projection | Z3a Qwen2.5-1.5B/3B (second family); 70B stays projection | partly closed (second family measured); 70B open | 실측 / HW한계 |
| **N5** | KV-cache growth no effect (S≤2048, batch 1, OPT-350M) | Z2 batched × context decode grid on OPT-1.3B fp16, B≤16, S≤2048 | addressed with measured transition + honest reach | 실측가능 |
| **N6** | Single environment, one session; per-board idle 30–34 W | Z3b second session re-measures P_idle + OPT-2.7B/6.7B anchors → session CV; s* recomputed | partly closed (2 sessions) | 실측가능 |
| **N7** | No device, circuit, silicon, interposer fabricated | unchanged | open (HW) | HW한계 |
| **N8** | W5 archive DOI unassigned; `check_aip.py` CI not wired | unchanged | open (외부 / external) | 외부 |
| **N9** | Portal submission not performed | forbidden unless user decides | open (외부) | 외부 |
| **N10** | Temporary Kaggle token | Create `pickle-orion-ne-r6-20261224` in signed-in Kaggle UI, capture to vault `KAGGLE_API_TOKEN`; at end Expire in UI + delete vault entry; existing `pickle-vigil-2nd-family-20261221` and `KAGGLE_AUTH_CODE` untouched | to complete | 외부 |

---

## D. Round-6 work map (Z1–Z4) → deliverables

| Block | What is measured/analysed | Outputs |
|---|---|---|
| **Z1** | Unified cross-architecture design law on committed R2–R6 records: E1 additive/overlap exposure; E2 compute time from per-precision achieved throughput (LOMO/LORO); E3 energy `P_idle T + e_flop·FLOPs + e_mem·bytes` (LOMO/LORO); E4 boundary `f* = 1 − T_comp B_slow/W`; E5 `s*` crossover; E6 `(B·S)*` KV boundary (uses Z2) | `summary.json` `z1` section; macros; SI tables; main Fig. 1 panels; LOMO/LORO error table |
| **Z2** | OPT-1.3B fp16 decode grid (B,S) ∈ {(1,128),(1,512),(1,2048),(4,512),(4,1024),(4,2048),(8,1024),(8,2048),(16,1024),(16,2048)}, policies resident + sync_pinned f=0.5; step time, energy/step, energy/token, isolated `T_comp`, `T_transfer`, `R_B`, KV bytes | `records_r6_t4.jsonl`; summary `z2`; SI kv-batch table; main text paragraph; Fig. 1 panel |
| **Z3a** | Qwen2.5-1.5B fp16 (fallback Qwen2.5-3B) second model family: resident prefill/decode, sync_pinned f=0.5 prefill/decode, overlap_pinned prefill | summary `z3_family`; SI table; projection-error table |
| **Z3b** | Session reproducibility: idle power (3×10 s after settle) + OPT-2.7B & OPT-6.7B anchors (same probe code as R5) | summary `z3_repeat`; session CV table; s* recomputed with R6 idle |
| **Z4** | TPU v5e-8 capability kernel, one short check | recorded verbatim in `run_info`/review |
| — | Manuscript rewrite (Clarity), new Fig. 1, tests, build checks, tag `ne-review-2026-12-24-r6`, CI, package, `NE-review-round6-orion.md` | — |

## Post-measurement analysis correction (2026-12-24, analysis only; grids unchanged)

The boundary algebra in Z1 item 7 above was written with an inverted sign:
it stated `f* = 1 − T_comp B_slow/W_dec`. From
`R_B = T_comp/(f·W_dec/B_slow) = (T_comp·B_slow/W_dec)/f`, the overlap ratio
reaches 1 at

    f* = T_comp · B_slow / W_dec,        R_B >= 1 iff f <= f*,

and the offloaded fraction is the measured `f = D/W_dec` (0 for a resident
point). Coordination dominates when *little* is offloaded (transfer small,
`R_B` large) and the link can be hidden when `f > f*`. The analysis script
(`code/experiments/analyze_gpu_energy_r6.py`) and the manuscript use this
correct closed form; no measurement grid, recorded value or acceptance
criterion changes. This note is added after the measurement session started and
is recorded as a correction, not a pre-measurement amendment.
