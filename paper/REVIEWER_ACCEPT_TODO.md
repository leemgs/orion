# NCS 리뷰어 Accept 관점 — 엄격 약점 점검과 보완 기록

대상: `leemgs/orion`, *Nature Computational Science* (Article, traditional
subscription = 게재비 0원). 점검 기준 커밋 `325baf0` (origin/main), 보완 커밋은
이 파일과 같은 커밋에 포함된다.

이 문서는 **리뷰어가 실제로 쓸 문장**을 기준으로 원고를 공격해 보고, (a) 이번에
직접 고친 것과 (b) 실험·저자 결정이 필요한 것을 분리해 둔 기록이다. 리뷰어에게
보이는 문서가 아니므로 한국어로 쓴다(`paper/submission/path_to_accept.md`와 같은
관례).

---

## 0. 냉정한 판정

- **규정 준수**: 위반 0건. 본문 2,950단어(≤3,500), 초록 150단어(≤150, 무인용),
  display item 4개(≤6), 참고문헌 46개(권고 ≤50), 섹션 순서·소제목 규칙 일치,
  Data/Code availability 독립 섹션, Overfull 0 / Undefined 0. (§6 표 참조)
- **Accept 확률을 좌우하는 것은 규정이 아니라 기여도와 증거 규모다.** 규정은
  이미 통과 상태이고, 남은 위험은 "이 정도 증거로 NCS Article인가"라는 편집·심사
  판단이다. 이번 보완으로 **부정적 결과 해석, 표 1의 추적 가능성, 사전등록
  출처, 그림 가독성, 코드 심사 문서**는 리뷰어 지적이 나오기 전에 막았다.
- **남은 P0 3건 중 ①②는 텍스트로 해결되지 않는다**: ① 가속기 원시 트레이스 부재
  (표 1 재도출 불가), ② 장치당 1회·합성 프로브 규모, ③ "정의 + 초등 부등식"으로
  읽힐 기여도 인식. ①②는 무료 Colab 재측정 1회로 상당 부분 줄일 수 있고, 그
  방법을 §5에 실행 순서로 적었다. ③은 공개 결과를 R_C/R_B로 재해석하는 실증
  비교 1건이 가장 효과적이며 저자 판단이 필요하다(§4 P0-3).

---

## 1. Scope fit — NCS에 맞는가 (사용자 강조 항목)

### 1-1. 저널이 말하는 범위 (1차 출처 확인, 2026-12-17)

| 항목 | NCS 원문 | 이 원고 |
|---|---|---|
| Aims & Scope | "development and use of computational techniques and mathematical models … application to address complex problems across a range of scientific disciplines", "frameworks that notably help to advance scientific research … methodologies that use computing capabilities in novel ways" (nature.com/natcomputsci/about/aims) | 계층 메모리 운영점을 기술하는 계산 방법론 + 측정 규약. ML에 한정하지 않는 이전(transfer) 가능성을 Discussion에 명시 |
| Article 정의 | "a substantial novel research study, with a complex story often involving several techniques or approaches" (nature.com/natcomputsci/content) | 기법은 여러 개(포인터체인, 계층 행렬, CUDA/XLA, 디스크 디코딩)이나, **"substantial"이 최대 약점** |
| Article 형식 | 본문 ≤3,500 / 초록 ≤150 무인용 / item ≤6 / Introduction(무제목)→Results→Discussion→Online Methods / Results·Methods 소제목, Discussion 소제목 없음 / 참고문헌 권고 ≤50 | 전부 일치 (§6) |
| 대안 유형 | **Analysis**: 기존 데이터의 새 분석으로 "novel and arresting conclusions", 본문 ≤3,500, 초록 100–150 | 해당 없음 — 이 원고는 새 측정을 만들므로 Analysis보다 Article이 맞다 |
| 대안 유형 | **Brief Communication**: 초록 ≤150, 제목 ≤10단어/90자, 본문 1,000–1,500, item ≤2, 참고문헌 ≤25 | 편집자가 "규모가 작다"고 판단할 경우의 **후퇴 option**. Fig. 2 + Table 1만으로 압축 가능(저자 결정) |

### 1-2. 판정

- **범위 안**: NCS는 알고리즘·프레임워크·방법론을 싣고, 메모리 계층은 NCS가
  다루는 계산과학 전반(전산화학·기후·재료)에서 반복되는 제약이다. 커버레터의
  "공통 보고 계층" 논리가 이 지점을 정면으로 겨냥한다.
- **위험**: ① 심사자가 "ML 시스템 측정 방법론"으로 읽으면 MLSys/SC 계열로 보낼
  수 있다. ② NCS 독자는 분야가 다양해 "이 좌표로 무엇을 새로 알게 되는가"를
  시스템 성능 향상보다 강하게 요구한다.
- **이번 보완**: Discussion에서 ML 밖 사례를 **구체 명사로** 제시하도록 고쳤다
  ("out-of-core sparse solver, a staging pipeline for simulation output, a
  compressed checkpoint reader"). 수치 없이 필드 적용만 서술해 근거 없는 주장을
  만들지 않았다. 커버레터는 이미 "reporting layer where communities meet" 논리를
  담고 있어 수정하지 않았다.
- **남은 판단(저자)**: Article로 밀지, 편집자 반응이 나쁘면 Brief Communication
  으로 압축할지. 지금 원고는 두 경우 모두 형식 요건을 만족하도록 여유가 있다
  (본문 2,950 / item 4 / 참고문헌 46).

---

## 2. 기여도 — 리뷰어가 쓸 공격 문장과 현재 방어

| # | 예상 리뷰어 문장 | 성격 | 현재 상태 |
|---|---|---|---|
| A1 | "R_C=C/W, R_B=T_comp/T_transfer는 **정의**일 뿐 발견이 아니다." | P0 | 부분 방어. Introduction 3번째 문단이 (i) 자기설명 순환 제거, (ii) 두 개의 floor와 진단→개입 대응, (iii) 반증 가능한 프로토콜을 기여로 못 박음. **정의를 넘는 것은 "비순환성 + floor + 보고 규약"이라는 논증**이며 Discussion이 "principal reusable output은 보고 규약"이라고 명시 |
| A2 | "하한은 max 3항의 초등적 부등식이다." | P0 | 부분 방어. Roofline과의 차이(잔류 floor ρD_nr, sustained 대역폭)를 수식 직후에 명시. **초등적이라는 지적 자체는 되받을 수 없다** — 대신 "초등적이지만 진단적으로 유용하다"로 논조를 잡았고, 그 유용성의 증거가 부정적 결과다 |
| A3 | "증거가 합성 프로브 + 355M 모델 1개 + VM 1대다." | P0 | 방어 불가(실험 필요). Discussion limitation에 그대로 공개. §5-1 재측정으로 완화 |
| A4 | "가속기 표 1은 원시 트레이스가 없어 재도출할 수 없다." | P0 | **이번에 크게 완화**: 점별 값 전체를 Supplementary Table 3으로 공개(31점), Table 1 평균 재구성 경로 명시, `export_paper_results.py`로 생성. 남은 것은 per-window 원시값 |
| A5 | "장치당 1회 실행, 창 반복은 독립 반복이 아니다." | P1 | 공개됨(Methods "Statistics and reporting"). 점별 범위(1.06–4.13×)와 대체 분모(1.52–2.83×)로 **방향이 평균 엔드포인트에 의존하지 않음**을 보임 |
| A6 | "핵심 예측(overlap)이 실패했는데 프레임워크가 유용한가?" | P0 | **이번에 보강**: 실패의 국소화(가산모형 MARE 6%/5%는 정확 → 실패는 ideal-overlap 가정), 세션 간 재현 실패, 간섭 측정 1.20×/1.07×로는 설명 부족, "하나 지지·하나 불지지, 평균하지 않음" 문단, Discussion의 "반증 조건" 문장 |
| A7 | "roofline/working-set 대비 점진적이다." | P1 | Introduction이 차이를 3문장으로 정리(동일 arithmetic intensity·working set에서 overlap 여부 구분 불가). **실증 비교 baseline은 없다** — 새 실험 없이는 못 채움 |
| A8 | "θ_C=0.5는 관례다." | P1 | 이미 해결: θ_B=1은 유도, θ_C는 관례로 선언, θ_C∈[0.40,0.60] 재라벨링을 Supplementary Table 2로 수치화 |

---

## 3. 이번 커밋에서 직접 고친 것

| 항목 | 내용 | 근거/검증 |
|---|---|---|
| 부정적 결과 해석 (Results) | 실패가 "diffuse"하지 않음을 명시: 가산예측 정확도 6%/5% → 좌표·서비스 타이밍은 규격대로, 깨진 것은 double buffering이 ideal-overlap 최대를 달성한다는 가정. 세션 간 재현 실패를 같은 문장에 결속 | `025_results_ncs.tex`, 매크로 `\DtOneEThreeSync`=6, `\DtTwoEThreeSync`=5 |
| 예측별 결산 문단 (Results) | "세 시험대에서 두 예측은 서로 다르게 선다" — 잔류 예측 지지/overlap 예측 불지지/평균하지 않음 | `025_results_ncs.tex` |
| 반증 조건 (Discussion) | "잔류가 더는 지연을 지배하지 않는데 의무 트래픽이 그대로인 측정", "두 floor로도 bound되지 않는 정책 이득"이 나오면 프레임워크가 반증된다고 명시 | `060_discussion.tex` |
| 가속기 강건성 (Results·Methods) | 15개 capacity-limited 점 **전부**에서 잔류점 대비 지연 초과(1.06–4.13×), 이상점(완전 잔류)을 분모에서 빼도 방향 유지(1.52–2.83×) | 신규 매크로 `\AccelPointRatioMin/Max`, `\AccelFastRatioMin/Max`, `\AccelCapPointWords` — `export_paper_results.py`가 커밋 JSON에서 생성 |
| 표 1 추적성 (SI) | **Supplementary Table 3** 신설: 3장치 × R_C 스윕 31점(R_C, R_B, T ms, 라벨). Table 1 평균 재구성 방법을 캡션·본문에 명시 | `generated_accel_points.tex` 자동 생성, `900_appendix.tex` |
| 사전등록 출처 (Methods) | 프로토콜 커밋 `a4027b9`(2026-12-01 11:23 UTC) → 측정 레코드 커밋 `5f499b5`(12:00 UTC) 순서를 명시. "독립 레지스트리가 아니라 저장소 등록"임을 밝힘 | git log로 확인 |
| 그림 활자 (NCS 5–7 pt) | 두 그림을 **인쇄 크기에서 그리도록** 스크립트 수정. Fig. 1: 라벨 7.0 pt / 눈금·범례 6.0 pt (렌더 폭 352 pt = 4.89 in). Fig. 2: 라벨 6.6 / 눈금 6.1 / 범례 5.9 pt (렌더 371 pt = 5.15 in) | PNG 폭·DPI 실측 + PDF 이미지 rect 실측 |
| 코드 심사 문서 | 루트 `README.md`에 NCS Code & Software Checklist 4항목(시스템 요구사항·설치·데모+예상 실행시간·재현 절차) 신설. 실행시간은 실제 측정(pytest 10 s, analyze 2.7 s, export 1.1 s, regime map 1.0 s, threshold 0.1 s, PDF 빌드 ~40 s) | 실측 |
| 체크리스트 답안지 | `paper/submission/CODE_SOFTWARE_CHECKLIST_GUIDE.md` 신설 — 스마트 PDF 각 칸에 그대로 옮길 문장 | — |
| 버전 고정 | Data availability에 태그 `ncs-review-2026-12-17` 명시(DOI 대체 수단). Code availability에 README가 체크리스트 4항목을 순서대로 담고 있음을 명시 | push 후 태그 생성 |
| 문서 정합성 | `code/README.md`의 "Some manuscript results still use 0.40"(사실 아님) 수정, legacy 스크립트의 Table 2/3·Figure 2 표기 제거, 루트/paper README 단어·쪽수 갱신 | — |

부수 효과: 본문 2,610 → 2,950단어(한도 3,500), 쪽수 27 → 28쪽, SI 4 → 5쪽
(신설 표 1쪽). 초록은 150단어 그대로(수정하지 않음).

---

## 4. 남은 약점 — 우선순위

### P0 (이대로면 major revision 또는 reject 사유)

- **P0-1 가속기 원시 트레이스 부재** — 표 1은 점별 요약에서만 재구성 가능.
  완화됨(Supplementary Table 3 + 재현 명령). 완전 해소는 §5-1.
- **P0-2 증거 규모** — 장치당 1회, 합성 프로브, VM 1대, 생산 스택 없음.
  §5-1(원시 트레이스 재측정) + §5-2(생산 스택 단일 사례)로 단계적 완화.
- **P0-3 기여도 인식** — "정의 + 초등 부등식"으로 읽힐 위험(A1·A2). 텍스트로
  더 밀어붙이면 과장이 되므로, **실증 비교 1건**(예: 공개된 offloading 스터디의
  보고 수치를 R_C/R_B로 재해석)이 가장 효과적. 저자 판단 필요.

### P1 (통계·재현성)

- **P1-1 세션 내 불확실성**: disk-tier MARE는 점별 값의 중앙값으로만 보고된다.
  커밋된 5 run/셀 기록으로 **셀 단위 bootstrap(10k, seed 고정) CI**를 계산해
  Results에 병기 가능. 새 측정 없음, `export_disk_tier.py` 확장 ~1시간.
- **P1-2 DOI**: 태그로 대체 중. Zenodo 예치 → DOI → Data/Code availability 갱신.
- **P1-3 가속기 비단조성 원인**: 완전 잔류점 timing artifact로 설명·공개했고
  harness에 warm-up을 넣었으나, 보고된 실행은 재측정 전. 재측정 시 자동 해소.
- **P1-4 소속·교신 이메일**: 원고는 성균관대 `leemgs@g.skku.edu`. 포털 메타데이터와
  일치 여부, 주소 생존 여부는 저자 확인 사항.
- **P1-5 Acknowledgements 6인 실명 게재 동의**.

### P2 (다듬기)

- 측정 스크립트(`cpu_hierarchy_probe.py`, `colab_regime_measurement.py`)의 콘솔
  출력이 한국어다. 문서화된 데모(`analyze_disk_tier.py`, `reproduce_regime_map.py`)는
  영어만 출력하므로 심사 차단 요인은 아니지만, 코드 심사자가 재측정하면 한국어
  요약 블록을 만난다. 영어 전환은 안전하지만 측정 스크립트 수정이라 이번에는
  손대지 않았다.
- Fig. 2a의 batch 64(#E69F00)와 batch 128(#D55E00)은 흑백 인쇄에서 구분이 약하다.
  점 모양을 batch별로 다르게 하면 개선.
- `paper/submission/`에 이전 저널 문서(`nc_*`, `cover_letter_nature.md`,
  `cover_letter_ncomms.md`)가 남아 있다. README에 historical로 표기돼 있으나
  포털 업로드 시 혼동 주의.
- 초록이 정확히 150단어라 여유가 0. 문장 하나만 늘어도 규정 위반이 되므로,
  초록 수정 시 `check_submission.py`를 반드시 먼저 돌릴 것.

---

## 5. 다음 단계 (실행 순서, 비용 포함)

### 5-1. 가속기 원시 트레이스 재측정 — 가장 값싼 P0 완화 (무료, 1–2시간)

1. Google Colab 무료 T4 런타임에서:
   `python code/experiments/colab_regime_measurement.py`
   (harness에 warm-up 제외가 이미 반영돼 있어 완전 잔류점 artifact도 함께 줄어든다.)
2. 같은 방식으로 TPU v5e 런타임 1회(가능하면 A100 유료 런타임 1회).
3. 출력된 **per-window JSONL**을 `code/results/colab_probe/`에 커밋 → Methods의
   "raw session outputs were not retained" 문장을 사실에 맞게 교체하고, Data
   availability에 원시 레코드 경로 추가, Supplementary Table 3은 그대로 유지.
4. 재측정 값이 기존 표와 다르면 **표·매크로를 새 값으로 재생성**하고 커밋
   (`export_paper_results.py`가 자동).

기대 효과: P0-1 완전 해소, P0-2·P1-3 부분 완화, "재현 가능"이라는 심사 핵심
요건 충족.

### 5-2. 생산 스택 단일 사례 — 기여도 논쟁 종결에 가장 효과적 (수일)

`code/experiments/prereg_backends.py`의 `torch-reference`/vLLM 백엔드로
`submission/preregistration.md`의 프로토콜을 1개 워크로드에 실행. 결과가
긍정이든 부정이든 **R_C/R_B가 정책 순위를 예측하는지**가 이 원고의 남은
과학적 질문이고, vLLM이면 심사자에게 "실제 시스템" 증거가 된다.

### 5-3. 저자 실행 항목

1. Zenodo(또는 Code Ocean)에 태그 `ncs-review-2026-12-17` 예치 → DOI 확보 →
   Data/Code availability에 기재.
2. NCS Code & Software Submission Checklist 스마트 PDF를 Adobe Reader로 열어
   `CODE_SOFTWARE_CHECKLIST_GUIDE.md`의 문장으로 채워 업로드.
3. 포털 메타데이터(Article, 제목, 초록, ORCID, Funding 없음, competing interests
   없음)와 소속·교신 이메일 확인.
4. 게재 확정 시 **Traditional subscription** 선택(게재비 0원). Gold OA는
   £9,390/$12,850/€10,850.
5. 권장 심사자 2–3인(메모리 시스템 / ML 시스템).

---

## 6. 저널 규정 재확인 (1차 출처, 2026-12-17)

| 규정 | 원문 | 현재 원고 | 판정 |
|---|---|---|---|
| 본문 | "up to 3,500 words, excluding abstract, Methods, references and figure legends" | 2,950 | 통과 (여유 550) |
| 초록 | "up to 150 words, unreferenced" | 150, 인용 0 | 통과 (여유 0) |
| Display item | "up to 6 items (figures and/or tables)" | 4 (Fig. 1, Table 1, Fig. 2, Table 2) | 통과 |
| 구조 | "Introduction (without heading) / Results / Discussion / Online Methods"; "Results and Methods … topical subheadings; the Discussion does not contain subheadings" | 일치 | 통과 |
| 참고문헌 | "as a guideline … up to 50" | 46 | 통과 |
| 제목 | Article 명시 한도 없음(Brief Communication만 10단어/90자) | 10단어/73자 | 통과 |
| Data availability | "must include a data availability statement"(Nature Portfolio reporting standards) | 독립 섹션 | 통과 |
| Code availability | "separate section after the data availability statement but before the references" | `080_*` 다음 `085_*` | 통과 |
| 코드 심사 | "For code/algorithm peer review … sharing of code during the peer review process" + Code and Software Submission Checklist | 공개 저장소 + 태그 + 체크리스트 답안지 | 통과 |
| 코드 라이선스·DOI | "license approved by the open source initiative", "DOI-minting repository … encouraged" | MIT ✓ / DOI 미확보(태그로 대체) | 라이선스 통과, DOI 남음 |
| LLM 사용 | "Use of an LLM should be properly documented in the Methods" | Methods "Use of AI tools and data provenance" | 통과 |
| Reporting summary | 생명·행동사회·생태 + 태양전지·레이저 주장에만 해당 | 해당 없음 | 불필요 |
| Supplementary | "may be accompanied by supplementary information" | 5쪽 SI | 통과 |

자동 점검: `python paper/check_submission.py` (본문·초록·item·참조·구조),
`python paper/check_build.py --references` (Overfull 0, Undefined 0, DOI/arXiv
39/39 등록), `pytest` 50 passed / 4 skipped.

CI 경고 하나는 **이슈가 아니다**: 워크플로가 "committed PDF differs from a fresh
build"라고 남기는데, CI의 TeX Live와 커밋 PDF를 만든 TinyTeX(TeX Live 2026)의
버전 차이로 stretchy brace 글리프 두 개(U+FE37/U+FE38)만 코드포인트가 다르다.
CI 빌드 PDF와 커밋 PDF의 텍스트를 문자 단위로 비교한 결과 28쪽 동일, 차이는
그 글리프 2개뿐이었다(공백 무시 비교). CI 결론은 success로 유지된다.

---

## 7. 리뷰어 문장 → 원고 위치 대응표

| 리뷰어가 물을 지점 | 지금 답이 있는 곳 |
|---|---|
| "왜 total latency로 나눈 비율이 아닌가?" | Introduction 2문단 끝, Results 식 (1) 직후("not circular: compares independently timed intervals") |
| "θ_C=0.5의 근거는?" | Results "declared convention"; Supplementary Table 2 재라벨링; Methods "Sensitivity to the residency convention" |
| "완전 잔류점이 이상해 보인다" | Results 가속기 절(대체 분모 1.52–2.83×), Methods "Fully resident point on fast devices" |
| "표 1을 어떻게 재도출하나?" | Supplementary Table 3, `export_paper_results.py`, Methods "Statistics and reporting" |
| "사전등록이 진짜인가?" | Methods "Two-tier decoding experiment"(커밋 해시·UTC 시각) |
| "예측이 실패했는데?" | Results 두 문단(국소화 + 결산), Discussion "preregistered failure" 문단 |
| "지연이 하한 아래로 내려간 기록이 있다" | Results "Because a true floor cannot be undercut … overestimated the true service times" |
| "분산·표본이 부족하다" | Methods "Statistics and reporting"(population CI 아님을 명시), Discussion limitation |
| "코드를 어떻게 실행하나?" | 루트 README 4항목 + `CODE_SOFTWARE_CHECKLIST_GUIDE.md` |
