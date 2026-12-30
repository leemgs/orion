# Nature Electronics 포털 제출 입력 가이드 (복사·붙여넣기용)

**대상:** *Nature Electronics* (ISSN 2520-1131), **Article**, **전통 구독형 경로(APC ₩0)**
**원고:** “Separating memory capacity from data movement in neural network inference”
**버전:** 저장소 `https://github.com/leemgs/orion`, 태그 `ne-review-2026-12-31`
**상태:** 이 가이드는 **최종 제출 직전 준비물**입니다. 포털(`mts-natelectron.nature.com`) 로그인과 **최종 제출 버튼 클릭은 저자가 직접** 합니다(에이전트는 로그인·제출을 수행하지 않았습니다). 아래 값은 포털 폼에 그대로 붙여넣을 수 있습니다.

---

## 0. 제출 전에 저자가 해야 할 일 (순서)

1. (선택, DOI 입력용) Zenodo에 이 저장소의 태그 `ne-review-2026-12-31`을 예치 → 발급된 DOI를 확보. **DOI는 아직 없습니다. 임의의 DOI를 입력하지 마세요.** `CITATION.cff`·`.zenodo.json`·`SHA256SUMS.txt`가 저장소 루트에 준비되어 있습니다. (제목·ORCID `0000-0003-1845-7132`·MIT 라이선스·"one Tesla T4 board with cross-device residency probes" 범위 문구는 원고와 맞춰져 있습니다.)
2. `mts-natelectron.nature.com` 로그인 → **Article** 선택 → **traditional subscription (₩0 APC)** 경로 선택. **Gold Open Access(유료)는 선택하지 마세요.**
3. 첨부 순서대로 파일 업로드(§7).
4. 폼 항목을 §1–§6에서 복사해 입력.
5. 마지막에 전체 PDF를 미리보기로 확인한 뒤 **저자가 직접 Submit** 클릭.

---

## 1. 논문 정보 (그대로 입력)

| 항목 | 값 |
|---|---|
| Article type | **Article** (primary research) |
| Title | `Separating memory capacity from data movement in neural network inference` |
| Running/Short title (있으면) | `Memory capacity versus data movement` (17자, 선택 항목) |
| Keywords | `memory hierarchy; data movement; energy per bit; neural network inference; roofline model` |
| Subject areas (있으면) | `Electrical and electronic engineering; Computer science; Energy efficiency` |
| Publishing route | **Traditional subscription (no APC)** |
| Peer review | Standard (named manuscript — **double-blind 아님**) |
| Previous submission disclosure | `NATMACHINTELL-A26073965` (Nature Machine Intelligence, editorial desk rejection without external review, 2026-07-20); `NCOMMS-26-105117` (Nature Communications, withdrawn by the author, 2026-12-17); `NATCOMPUTSCI-26-5657` (Nature Computational Science, editorial desk rejection without external review, 2026-12-24 06:07 KST). 2026-12-31 Gmail 재확인 결과 이 원고의 이전 투고는 위 3건뿐이며, 다른 논문(Machine Intelligence `NATMACHINTELL-A26127729` "Situation engineering" 등)은 포함하지 않습니다. |

---

## 2. Abstract (150 words, 참조 없음 — `abstract_NE.txt`와 동일)

```
Neural network inference is limited less by arithmetic than by moving data across the memory hierarchy—from on-die caches to high-bandwidth memory and storage—and movement dominates energy. We give an operating point two measurable ratios: the share of active data that fits in fast memory, and compute time relative to the transfer it must hide. A service-time bound yields two floors no policy removes, an energy floor follows from the same bytes, and a reporting contract makes both recomputable. On one Tesla T4 board the ratios become a design law of three constants predicting latency, energy and three boundaries: the offloaded fraction where transfer becomes critical, the batch and context at which key–value caches outweigh weights, and the speed-up at which a second package repays idle power. Preregistered probes on a host processor, three accelerators, four model families, batched decoding and board power test the law, failures included.
```

> 주의: 초록 단어 수는 **150단어**가 상한입니다(현재 정확히 150단어). 포털이 문장을 나눠 저장하더라도 위 문단 전체를 한 번에 붙여넣으세요. 문구를 바꾸면 단어 수가 상한을 넘을 수 있으니 그대로 두세요.

---

## 3. 저자·소속·ORCID

| 순서 | Role | 이름 | 이메일 | ORCID | 소속 |
|---|---|---|---|---|---|
| 1 | **Corresponding author** | Geunsik Lim (임근식) | `leemgs@g.skku.edu` | `0000-0003-1845-7132` | College of Information and Communication Engineering, Sungkyunkwan University (SKKU), Suwon, South Korea |

- 단일 저자. 소속 1개.
- **Affiliation (영문 그대로 붙여넣기):** `College of Information and Communication Engineering, Sungkyunkwan University (SKKU), Suwon, South Korea`
- Corresponding author 연락처는 상세 주소가 필요하면 SKKU 대표 주소(`2066 Seobu-ro, Jangan-gu, Suwon-si, Gyeonggi-do 16419, Republic of Korea`)를 사용하세요.

---

## 4. 선언 항목

| 포털 항목 | 입력할 값 |
|---|---|
| Competing interests | `The author declares no competing interests.` |
| Funding | `This research received no specific funding.` |
| Author contributions | `Geunsik Lim: Conceptualization, Formal analysis, Investigation, Methodology, Software, Validation, Visualization, Writing – original draft, Writing – review & editing.` |
| Acknowledgement | `The author thanks the provided cloud notebook runtimes for the Tesla T4 GPU sessions used in the preregistered measurements.` (원고 `090_ack.tex`와 일치) |
| Use of AI tools | `AI coding assistants (Anthropic Claude through Claude Code and, earlier in the project, the claude.ai chat interface for text revision and reference-list checking, and OpenAI Codex) were used for code, analysis scripts and text; this is disclosed in the Methods subsection "Use of AI tools and data provenance". AI tools are not authors.` |
| Preprint | 없음 (미게시) |
| Related manuscripts | 없음 (다른 저널 심사 중 아님). 이전 투고 이력은 §1에 기재. |

---

## 5. Data availability (Data availability 폼에 붙여넣기)

```
All data supporting the reported processor, accelerator, GPU-energy and language-model measurements are included in the public repository at https://github.com/leemgs/orion (the version accompanying this manuscript is the repository tag ne-review-2026-12-31), under code/results/cpu_probe/, colab_probe/, disk_tier/, gpu_energy/, gpu_energy_r3/, gpu_energy_r4/, gpu_energy_r5/, gpu_energy_r6/, gpu_energy_r7/, hardware_context/ and diagnostics/. These directories contain the raw per-window JSONL records, the machine-readable JSON summaries used in the text and tables, the recomputed label counts and R_B bootstrap summaries, the diagnostic robustness summary recomputed from those records, and the datasheet constants of the analytical hardware context with their sources. For the three earlier accelerator probes (T4 legacy, A100, TPU) only per-point summaries exist because the raw session outputs were not retained; the per-point values behind Table 2 are tabulated in Supplementary Table 3. No HBM2 accelerator was measured; no device, circuit, silicon or interposer was fabricated. Archive metadata for a persistent deposit (CITATION.cff, .zenodo.json, SHA256SUMS.txt) is included at the repository root; no archive DOI is assigned to this release. Corrections applied to analysis constants (for example the off-chip DRAM access energy) are recorded in paper/submission/ERRATA.md; the historical preregistered protocol documents are preserved unmodified as records.
```

## 6. Code availability (Code availability 폼에 붙여넣기)

```
The analysis and measurement code is available at https://github.com/leemgs/orion under the MIT licence. code/experiments/ contains the processor probes, the two-tier decoding harness and analysis, the GPU energy probes and analyses for Rounds 2–7 (gpu_energy_probe.py, gpu_energy_r3_probe.py ... gpu_energy_r7_probe.py and the matching analyze_gpu_energy*.py), the sensitivity and uncertainty recomputation, the diagnostic robustness re-analysis (robustness_diagnostics.py), and the analytical hardware-context generator. The repository README documents system requirements and versions, installation and expected duration, a demonstration run, and the commands that regenerate every number, table and figure. A separately labelled simulated backend is test-only and is not used as evidence.
```

> 선택 항목(Code and Software Submission Checklist)은 `NE_SUBMISSION_CHECKLIST.md` §4의 답변과 `CODE_SOFTWARE_CHECKLIST_GUIDE.md`의 문구를 사용하세요.

---

## 7. 파일 업로드 순서와 매핑

| 업로드 순서 | 포털에서 요구하는 파일 | 패키지의 파일 | 비고 |
|---|---|---|---|
| 1 | Article (main manuscript PDF) | `manuscript.pdf` (= `paper/main.pdf`) | Fig. 1–3·Table 1–3 포함 |
| 2 | Supplementary Information (PDF) | `supplementary.pdf` | Supplementary Notes + Tables 1–31 |
| 3 | Cover letter | `cover_letter_NE.pdf` (동일 내용 `cover_letter_NE.md`) | 포털이 텍스트만 받으면 `.md` 내용을 붙여넣기 |
| 4 | Figures (개별 파일, 선택) | `orion_design_law.png` → Fig. 1, `orion_hardware_context.png` → Fig. 2 (analytical + measured T4 anchor), `orion_disk_tier.png` → Fig. 3 | 그림은 본문 PDF에도 포함. 400 dpi PNG |
| 5 | Checklist / 기타 | `NE_SUBMISSION_CHECKLIST.md`, `ne_compliance_report.md`, `abstract_NE.txt`, `ERRATA.md`(정정 기록) | 필요 시에만 |

- `NE_upload_files.zip` = 위 1–4(+PDF) 묶음. `orion_NatureElectronics_submission.zip` = 검토용 전체 패키지(LaTeX 소스 포함).
- 파일 무결성: `SHA256SUMS.txt`로 확인.

---

## 8. DOI / arXiv / Zenodo 입력란

- **DOI 입력란은 비워 두거나 “assigned upon deposition”으로 표시**하세요. 현재 DOI는 **없습니다.**
- 저자가 Zenodo에 태그 `ne-review-2026-12-31`을 예치하면:
  1. 발급된 DOI(예: `10.5281/zenodo.XXXXXXX`)를 `CITATION.cff`·`.zenodo.json`·`paper/section/080_data_availability.tex`의 “no archive DOI” 문구와 함께 갱신,
  2. 포털의 Data/Code DOI 칸에 기입.
- 기존 데이터 문구의 “no archive DOI is assigned to this release”가 남아 있으면 DOI를 넣은 뒤 반드시 같은 표현을 지워 주세요.

---

## 9. 제출 전 마지막 확인 (저자용)

- [ ] Publishing route: **Traditional subscription (₩0 APC)** — Gold OA(유료) 아님
- [ ] Article type: **Article**
- [ ] Title·Abstract가 §1·§2와 일치(150단어)
- [ ] 저자·소속·ORCID 1건 확인
- [ ] Competing interests / Funding / Author contributions 입력
- [ ] 업로드 순서: manuscript → supplementary → cover letter → (figures)
- [ ] 이전 투고 이력 공개 문구가 포털 이력란에 있음
- [ ] DOI 칸은 비움(Zenodo 예치 전) — 가짜 DOI 금지
- [ ] 미리보기 PDF에서 Fig. 1–3·Table 1–3·참고문헌 50편 렌더 확인
- [ ] **최종 Submit는 저자가 직접 클릭**
