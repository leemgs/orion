# Path to Accept — 투고 이력과 현재 기준 (Nature → Nature Communications → Nature Computational Science)

> **현재 투고처: *Nature Computational Science* (Article, Traditional
> subscription = 게재비 0원).** 아래 "2026-12-17 — Nature Computational
> Science 전환" 절이 최신 기준이고, 그 뒤의 절들은 투고 이력(Nature 본지 →
> Nature Communications → 현재)이다. 실험 설계·증거 범위에 관한 내용은
> 이력 절에서도 그대로 유효하다. 원칙은 하나다: **근거 없는 주장·결과를 만들지
> 않는다.** 텍스트·형식으로 해결 가능한 것은 즉시 반영했고, 실험이 필요한 것은
> "저자 실행 필요"로 구분한다.

---

## 2026-12-17 — Nature Computational Science 전환 (현재 기준)

### 왜 여기인가
- Nature Communications(NCOMMS-26-105117)는 **Gold OA만 가능**해 게재료가
  발생하므로 2026-12-16 철회했다. Nature Computational Science는 하이브리드라
  **Traditional subscription 경로를 고르면 APC 0원**(Gold OA는
  £9,390/$12,850/€10,850)이다. 저자의 조건(채택 시 0원)을 만족한다.

### 공식 가이드 확인 결과 (2026-12-17, nature.com/natcomputsci)
Article 유형: 본문 **3,500단어 이하**(초록·Methods·참고문헌·그림설명 제외),
초록 **150단어 이하·무인용**, 표시항목 **6개 이하**, 참고문헌 통상 **50개 이하**,
구조는 **Introduction(제목 없음) → Results → Discussion → Online Methods**,
Results·Methods는 주제형 소제목, Discussion은 소제목 금지,
**Data availability** 필수, **Code availability는 그 다음·참고문헌 앞**에 별도
섹션. 초기 투고는 형식 자유(PDF 허용). 생명과학용 Reporting Summary는 해당 없음.
커스텀 코드가 핵심이면 코드 피어리뷰 대상이며 Zenodo/Code Ocean DOI와 OSI
라이선스를 권장한다. AI 사용은 Methods에 공개(이미 반영).

### 이번에 반영한 것 (근거 범위 안에서만)
1. **초록 199 → 150단어**로 재작성(무인용 유지, 주장 범위 동일).
2. **구조 전환**: `Results` 제목 추가, 주제 소제목을 subsection으로 내리고,
   Data/Code availability를 Methods 밖 **별도 섹션**으로 분리해
   Methods → Data → Code → References 순서로 재배치.
3. **Methods에 "Assumptions of the bound" 신설**: 집계 용량, 단일 병목 링크,
   정책 독립적 필수 트래픽, 허용된 동시성, 스텝 간 큐잉 없음 — 다섯 가정과
   각각이 깨질 때 비율의 의미가 어떻게 달라지는지 명시.
4. **θ_C 민감도 정량화(새 측정 없음)**: 커밋된 disk_tier 기록에서 두 세션을
   θ_C ∈ {0.40…0.60}으로 재라벨링. 양 끝에서 세션당 16셀 중 2셀이
   capacity↔I/O로 바뀌고 coordination 라벨은 불변, 연속 비율도 불변
   (Supplementary Table 2). `code/experiments/threshold_sensitivity.py`가
   `threshold_sensitivity.json`과 LaTeX 매크로를 생성.
5. **Discussion 보강**: 좌표가 기계학습에 한정되지 않는다는 범위 진술(검증하지
   않았음을 명시), 다섯 가정이 비율의 의미를 바꾸는 지점 명시.
6. **자동 점검 교체**: `check_submission.py` 기본 기준을 `ncs`로 바꾸고
   단어·초록·표시항목·참고문헌 한도와 **섹션 순서/Results 제목/Discussion
   소제목 금지**를 검사.
7. **문서·패키지 전환**: 커버레터(NCS판)·사전 문의서(NCS판)·NCS 준수 감사
   신설, 이전 Nature/Nature Communications 문서는 "historical" 표시,
   `code/README.md`의 legacy 시뮬레이션 절을 "증거 아님"으로 명시,
   업로드 zip을 NCS판으로 재생성.

### 저자 결정·작업 (제가 임의로 하면 안 되는 것)
- **LICENSE 추가**(MIT/Apache-2.0 등): 저장소에 라이선스가 없어 기본 저작권
  상태이고, NCS는 코드 재사용 가능한 공개를 기대한다. 선택은 저자 권한.
- **게재 모델 선택**: 포털/수락 단계에서 Traditional subscription 선택.
- Zenodo 등 영구 보관 DOI 확보 후 Data availability에 추가.
- 포털 메타데이터(저자·소속·ORCID·CRediT·funding·competing interests) 최종 확인.

### 남아 있는 과학적 한계 (텍스트로 해결 불가)
- 가속기 측정 원시 이벤트 트레이스 미보존(R-D), 오버랩 예측 실패·비재현
  (E3·E4), 합성 프로브·355M 모델·공유 VM 1대라는 증거 규모. NCS도 이 부분은
  리뷰에서 문제 삼을 가능성이 높다. 아래 P0/P1 실험 항목이 그대로 유효하다.

---

## 2026-12-04 — Nature 본지 확정 후 엄격 리뷰와 Accept 필수 TODO (이력)

> 투고 이력 메모: 이 절은 Nature 본지를 기준으로 작성된 뒤 Nature
> Communications(2026-12-13)와 Nature Computational Science(2026-12-17)로
> 투고처가 바뀌었다. 형식 수치(단어·쪽수)는 당시 기준이며 현재 기준은 위 절이다.

### 제목 판단: 변경하지 않음
"Separating memory capacity from data movement in neural network inference"
(73자)를 유지한다. Nature 규정(≤75자, 약어·숫자·구두점 없음)을 충족하고, 논문이
실제로 하는 일(두 제약의 분리)만 말하며 입증되지 않은 결과(예: 정책 예측)를
주장하지 않는다. "~ predicts ~"처럼 결과를 주장하는 제목은 E3·E4 실패와
모순되므로 쓰면 안 된다.

### 현실적 평가
현재 증거로는 Nature 본지 **desk reject 가능성이 매우 높다**. 형식·서술 문제는
아래처럼 해소했지만, 거절 사유의 핵심(R-A~R-D)은 텍스트로 고칠 수 없고 P0 실험이
필요하다. P0 없이 투고한다면 거절 후 transfer(예: Nature Computational Science,
Nature Communications)를 염두에 둔다.

### 예상 거절 사유 (리뷰어 관점, 심각도 순)
- **R-A 중요도·일반성 (desk 단계).** 기여가 좌표계·하한·보고 규약이고, 좌표가
  정책 선택이나 속도 향상을 *예측한다*는 증거가 없다. Nature 편집자는 "광범위한
  독자에게 중요한 새 결과"를 요구한다.
- **R-B 핵심 예측 실패.** 실모델 실험에서 오버랩 예측(E3·E4)이 실패했고 세션
  간 재현되지 않았다(r = 0.13, 0.06, 기준 ≥0.8). 정직하게 보고했지만 프레임워크의
  두 축 중 하나가 실증 지지를 받지 못한 상태다.
- **R-C 증거 규모.** 합성 레이어 스택, 3.55억 파라미터 모델, 공유 VM 1대, 운영
  서빙 스택·수십억 파라미터 모델·정책 비교 없음.
- **R-D 데이터 무결성.** 가속기 측정의 원시 출력이 보존되지 않았고 AI가 요약값을
  전사했다. 표 1을 원시 기록에서 재도출할 수 없다(Methods에 공개됨). 리뷰어가
  가장 먼저 문제 삼을 가능성이 높다.
- **R-E 신규성.** "계층형 roofline의 재명명 아닌가"라는 질문. → 서론에
  cache-aware·hierarchical roofline 대비 차이를 명시해 부분 대응(아래).
- **R-F 수학적 자명성.** 식 (4)(5)는 정의에서 바로 나온다. → 기여를
  "식별 가능한 좌표와 보고 규약"으로 한정하는 현 서술을 유지.
- **R-G 실행 주체.** 처리기·디코딩 실험은 AI 어시스턴트가 실행. 공개는 되어
  있으나 독립 재현(P1-6)이 없으면 신뢰성 우려가 남는다.

### 이번에 직접 수정한 것 (근거 범위 안에서만)
1. 요약·서론: "inference dominates the cost" → "accounts for much of"(인용
   문헌이 '지배'를 정량 입증하지 않음), "any operating point" → "an operating point".
2. 서론: Roofline 확장(Ilic 2014 cache-aware; Yang 2020 hierarchical, 둘 다
   Crossref 확인) 대비 차이를 한 문장으로 명시(R-E).
3. 처리기 결과: sysfs 공칭 LLC를 C_fast로 쓴 점이 보고 규약(표 2, "usable")과
   어긋나므로, 공유 VM에서 사용 가능 용량은 측정하지 않았고 R_C는 상한값임을 명시.
4. 가속기: "고대역 장치라서 효과가 작다"는 미검증 인과 설명 삭제 → 관찰만 기술,
   원인 미규명 명시.
5. 디코딩 실험: E2 서술을 실제 기준(바닥값의 95% 이상)과 일치시키고, 하한을
   밑도는 기록이 별도 측정 시간의 과대추정을 뜻하며 원인은 미규명임을 명시.
   E3이 전체로는 미충족인데 "confirmed"라 쓴 표현을 "met / accurate"로 정정.
   Pearson r에 셀 수(16)와 사전 기준(≥0.8) 병기.
6. 커버레터·사전 문의서 문구를 원고와 일치시킴.

### Accept 필수 TODO — 저자 실행 필요 (임의 생성 금지)
**P0 — 없으면 거절 사유가 그대로 남음**
1. **가속기 측정 재실행 + 원시 이벤트 트레이스 보존** (R-D). 최소 T4·A100급
   2종, 워밍업 제외가 들어간 현재 하네스로, CUDA event 타임스탬프·소프트웨어
   버전·장치 ID를 그대로 커밋. 표 1을 원시 기록에서 재생성.
2. **사전등록 확인 실험** (R-A·R-B·R-C). `preregistration.md` 그대로: 전용
   하드웨어 2대 이상, 가속기 2종 이상, 8B급 이상 실모델, vLLM / DeepSpeed /
   FlexGen 정책 비교. 핵심 질문: (R_C, R_B)가 표본 밖에서 정책 순위·속도
   향상을 예측하는가. 실패해도 그대로 보고. 실행 순서는 `RUN_STEPS.md`.
3. **오버랩 재현성** (R-B). 전용 머신에서 디코딩 실험 반복 세션(≥3) —
   공유 VM의 대역폭 변동(1.2–4.4 GB/s)을 배제.

**P1 — 리뷰 단계에서 거의 확실히 요구됨**
4. 처리기 C_fast 실측(베어메탈 또는 resctrl/CAT로 LLC 할당 고정) — R_C 상한 문제 해소.
5. 코드·데이터 릴리스를 Zenodo 등에 보관해 DOI를 받고 Data availability에 기재;
   저장소에 **LICENSE** 추가(저자가 선택).
6. 제3자(공동연구자 등)의 독립 재현 1회 이상.

**P2 — 형식·선택**
7. 분량 추정 6.4쪽(물리과학 기준 6쪽 초과, 하드 리밋 8쪽 이내). 줄이려면 표 2를
   SI로 이동하는 것이 유일한 큰 수단이나, 핵심 산출물이라 본문 유지를 권장.
8. P0 결과가 나오면 요약·결론을 결과에 맞게 다시 쓰고, 성공을 가정한 문구를 미리
   넣지 않는다.

---

## 투고처 변경 — Nature Communications (2026-12-13)

투고처를 Nature Communications(Article)로 확정. 반영: 초록에서 참고문헌 인용
제거(NC 초록은 인용 금지), 초록 굵은 글씨 해제, `check_submission.py` 기본
기준을 NC로 변경(제목 15단어, 초록 200단어·무인용, 본문 ~5,000단어, 표시
항목 10개, 참고문헌 ~70개; `--journal nature`로 이전 기준 유지),
`cover_letter.md`를 NC판으로 교체(Nature판은 `cover_letter_nature.md`).
`presubmission_enquiry.md`는 Nature용이므로 NC 투고에는 쓰지 않는다.
NC는 초기 투고 형식이 자유이므로 'Results' 제목이 없는 현재 구조도 허용된다.

---

## 최신 갱신 — 탐색적 2단계 디코딩 실험 (P0 아님)

P0(가속기 2종 이상, vLLM/DeepSpeed/FlexGen, 8B/70B, 2대 이상 기계)은 이
환경(GPU 없음, 4 vCPU)에서 실행할 수 없어 **여전히 미충족**이다. 대신 GPT-2
medium을 RAM+디스크 2단계로 디코딩하는 탐색 실험을 프로토콜 사전 고정 후 2회
세션 수행했다(`disk_tier_protocol.md`, `code/results/disk_tier/`). 결과:
잔류율 방향(E1 8/8)과 동기 스트리밍의 가산 비용(오차 5–6%)은 지지; **오버랩
예측(E3·E4)은 실패하고 세션 간 재현되지 않음**(E2는 2차 세션 91.2%로 기준
미달). 원고에 음성 결과로 그대로 반영했다. 이는 R1·R3을 해소하지 않는다.

---

## 즉시 반영 완료 vs 추가 실험·검증 필요 (2026-12 기준)

**직접 수정해 반영함 (원고·문서):** Nature 형식 요건(제목·요약·본문 길이,
섹션 순서, 이중 간격), 표·그림 폭(overfull 0), 참고문헌 44건 인용·DOI
레지스트리 36건 확인, AI 사용·무연구비·감사 동의 공개, 탐색 실험(음성 결과
포함)과 SI·Methods·커버레터·사전 문의서 일관 반영, 후속 시험 설계에 "전용
하드웨어·반복 세션" 추가.

**추가 실험이 필요함 (이 환경에서 불가, 임의 생성 금지):**
1. 가속기 2종 이상에서의 사전등록 격자 실험과 원시 이벤트 트레이스(P0).
2. vLLM·DeepSpeed-Inference·FlexGen 운영 스택 정책 비교(P0).
3. 8B/70B 규모 실모델, 2대 이상 독립 기계(P0).
4. 오버랩 이득이 전용 하드웨어에서 재현되는지 반복 세션(탐색 실험에서 비재현).
5. 에너지 측정(원고는 주장하지 않음).

**검증·저자 작업이 필요함:** 식별자 없는 참고문헌 8건 개별 확인, CRediT 역할,
소속·이메일·ORCID, Zenodo DOI, 가속기 원시 출력 확보, GitHub Actions 최초
실행, presubmission enquiry 발송.

---

## 0. 정직한 판정 — Nature 편집자·리뷰어 관점

**형식: 충족.** Nature Article 형식 요건(아래 §1)을 모두 맞췄고, 자동 점검으로
검증된다.

**과학적 판정: 현 상태로는 desk reject 가능성이 매우 높다.** Nature의 핵심
기준은 "탁월한 과학적 중요성"과 "분야 밖 독자에게 의미 있는 결론"이다. 이
원고는 측정 규약(reporting contract)과 소규모 proof-of-concept이며, 스스로
production 효과크기·정책 순위·에너지·장치별 경계값·모집단 일반화를 유보한다.
Nature Communications 기준에서도 자체 referee 시뮬레이션은 "유의성 부족으로
reject"였고, Nature 본지의 문턱은 그보다 훨씬 높다. 이 판단은 텍스트 수정으로
바뀌지 않는다.

**권고.** (1) 본 투고 전에 Nature의 **presubmission enquiry**(편집자 사전
문의, 공식 제도)를 먼저 보내 범위 적합성을 확인한다. 커버레터에도 같은 질문을
넣어 두었다. (2) 아래 P0 실험 결과를 확보한 뒤 본 투고하는 것이 현실적인
경로다. (3) P0 확보 전 투고가 꼭 필요하면 Nature Communications 또는 전문
학회(MLSys, ASPLOS, ISCA, SC 등)가 현 증거 수준에 맞는다.

### 예상 거절 사유 (엄격한 리뷰어 관점, 심각도순)

| # | 예상 지적 | 근거 | 텍스트로 해결? |
|---|---|---|---|
| R1 | **새 현상·결과가 없다.** 기여가 측정 규약이며 결론의 귀결(consequence)이 입증되지 않음 | 원고가 예측력·정책 순위를 "open test"로 명시 | 불가 — P0 |
| R2 | **신규성 점진적.** R_C=working-set 상주율, R_B=Roofline식 compute/transfer 균형의 재조합 | 서론이 "narrow gap"이라 스스로 기술 | 불가 — P0이 신규성 근거 |
| R3 | **증거가 합성 마이크로 프로브.** d=2048 layered matrix, pointer chase; 라벨은 규칙에서 연역되어 독립 검증 아님 | Results·Discussion에 명시 | 불가 — P0/P1 |
| R4 | **분야 밖 독자 관심 부족.** 컴퓨터 시스템 내부 문제로 읽힘 | Nature는 CS 논문을 광범위한 파급이 있을 때만 게재 | 일부 — 에너지·재현성 위기와 연결은 P0-1·P2-8 결과가 있어야 설득력 |
| R5 | **통계적 근거 약함.** 장치당 1대, 머신 내 반복만, 가속기 CI 없음, 유의성 검정 없음 | Methods·Discussion에 명시 | 불가 — P1 |
| R6 | **측정 artifact가 표에 남음.** A100/TPU의 fully-resident 점; warm-up 수정 후 재측정 안 함 | Methods에 명시 | 불가 — P1-5 |
| R7 | **"규약이 상충 결과를 해소한다"는 핵심 동기 미입증** | 커버레터·Discussion의 동기 | 불가 — P0-1 |

---

## 1. 완료됨 — 이번 Nature 재정비에서 직접 수정 (DONE)

- [x] **제목 교체 (95 → 73자).** "Separating memory capacity from data movement
      in neural network inference". Nature 규정(≤75자, 숫자·약어·구두점 없음,
      분야 밖 독자 이해 가능) 충족, 원고가 실제로 하는 일(두 제약의 분리)만
      서술하고 성능 결과를 주장하지 않음. SI·README·코드 문서도 동기화.
- [x] **Summary paragraph 재작성 (199단어).** Nature 지정 구조(기초 도입 →
      배경·근거 → "Here we introduce…" → 일반적 맥락), **참고문헌 인용 포함**,
      수치·약어·기호 제거. 주장 범위는 본문 증거와 동일.
- [x] **본문 분량 3,050 → 약 2,170단어** (Nature: 표시항목 4개 기준 약 2,500).
      삭제가 아니라 기술적 세부를 Methods로 이동: CPU layered-matrix 결과,
      fully-resident 측정 artifact 상세, reproducibility boundary. 모든 한계·
      단서 유지, 수치는 생성 매크로 그대로.
- [x] **Nature 구조.** 서론 제목 없음; 주제형 소제목(≤40자); Discussion;
      **main references → Methods(Data/Code availability 포함) →
      Acknowledgements → Author contributions → Competing interests** 순서.
      번호 없는 절로 바꾸면서 생긴 "Section N" 교차참조를 문장으로 교체.
- [x] **그림.** 그림 내부 제목 제거(Nature는 캡션에 제목), 300 dpi로 재생성
      (`reproduce_regime_map.py`, 정의·라벨 동일).
- [x] **저장소 정합성(리뷰어가 실제로 여는 곳).** 코드 README의 "three intrinsic
      operating regimes separated by abrupt, phase-like transitions" 및 과거
      과장 제목("Intrinsic regime-dependent limits govern…")을 원고 주장과
      일치하도록 수정. 원고는 불연속을 명시적으로 부정한다.
- [x] **자동 점검 강화(`check_submission.py`).** Nature 기준: 제목 ≤75자,
      summary ≤200단어 + 인용 필수, 본문 ≤3,000단어, 소제목 ≤40자, main 참고문헌
      ≤50; 금지 표현 검사를 README 3개까지 확대. citation key를 단어로 세던
      버그 수정.
- [x] **2차 점검에서 찾은 Nature 형식 누락 3건 수정.** 공식 가이드 원문 대조로
      발견: (1) "Contributions should be double-spaced" → 본문·summary 모두 2배
      줄간격; (2) summary는 "bold first paragraph" → 굵은 글씨, "Abstract" 제목
      제거; (3) "Tables have a short, one-line title in bold text" → Table 1·2에
      굵은 한 줄 제목 추가(Table 3은 이미 충족).
- [x] **인쇄 쪽수 점검.** Nature 가이드: 물리과학은 평균 6쪽, 생명·사회과학은
      8쪽을 넘지 않는 것이 일반적(최종 분량은 편집자 재량). 가이드의 기준점
      (본문 약 2,500단어+표·그림 4개 = 6쪽, 약 4,300단어+5~6개 = 8쪽, 표·그림
      1개 약 270단어, 큰 항목 약 600단어)으로 추정하면 **약 6.2쪽**(요약 199+
      본문 2,169단어, 표·그림 4개 중 Table 3이 큰 항목). 8쪽 기준에는 여유가
      있고 6쪽 기준에는 경계선이다. `check_submission.py`가 이 추정을 매번
      계산한다(8쪽 초과 시 실패, 6쪽 초과 시 경고). 심사용 PDF의 22쪽은 줄
      번호·2배 줄간격 판본이라 인쇄 쪽수가 아니며 Nature에 쪽수 제한이 없다.
      초기 제출 파일은 본문+그림 한 파일 30 MB 이하이며 현재 0.5 MB.
- [x] **AI 사용·데이터 출처 공개 (연구윤리).** 저장소 이력상 Claude 공동작성 커밋
      45건, Codex 커밋 9건이며, 원고에 공개 문구가 없었다. Nature(Springer
      Nature AI 정책)는 글쓰기 지원·방법 제안 등을 "사람의 감독·검증과 **공개**를
      조건으로" 허용하고, 공개 없이 핵심 연구 추론을 AI에 맡기는 것은 허용하지
      않는다. Methods에 "Use of AI tools and data provenance" 소절을 추가하고
      커버레터에 한 문장을 넣었다. 이력에서 확인되는 사실만 적었다: CPU 측정은
      AI 에이전트가 클라우드 샌드박스에서 실행(현재 원자료와 C 커널은 Codex,
      초기판은 Claude), 가속기 측정값은 저자가 얻은 출력을 AI가 JSON으로 옮겨
      저장(원본 출력 미보존). `check_submission.py`가 이 공개 문구가 삭제되면
      실패하도록 막는다.
- [x] **(저자 확인 완료) 사용한 AI 도구는 Claude와 Codex뿐.** Methods에 "No other AI
      tools were used."로 반영.
- [x] **(저자 확인 완료) 감사의 글에 이름이 있는 6명(Donghyeon Kang, Seungmin Oh,
      Yunsu Lee, Wooyeon Lee, Hyoyoung Kim, Heekuk Lee)의 동의.** 커버레터에
      "Everyone named in the Acknowledgements has agreed to be named." 반영.
- [x] **(저자 확인 완료) 측정 실행 주체.** (a) CPU 측정은 클라우드 샌드박스에서
      실행(AI 어시스턴트를 통해 공개 스크립트로 실행), (b) 가속기 측정(T4·A100·TPU)은
      저자가 직접 실행하고 AI가 출력 결과를 JSON으로 옮겨 저장. Methods에 반영.
      (CPU 측정의 "누가 실행 버튼을 눌렀는가"는 저자 확인이 모호해 "어시스턴트를
      통해 실행"으로 서술 — 저자가 직접 실행했다면 그렇게 고칠 수 있음.)
- [ ] **(저자 확인 필수) Author contributions의 CRediT 역할.** 현재 G.L.이
      "Software, Writing – original draft, Investigation"을 모두 맡은 것으로
      적혀 있으나, 코드·초안·CPU 측정은 AI가 수행했다. 저자 본인의 실제 기여에
      맞게 조정하라(Nature는 AI를 저자로 인정하지 않으며 책임은 저자에게 있다).
- [x] **Funding statement 기재.** 저자 확인에 따라 "This research received no
      specific funding."로 기재(감사의 글 다음, Nature 순서). 점검 경고 해소.
- [x] ~~(저자) Funding statement 누락 경고.~~ 점검 스크립트가 매번 경고한다.
      Nature 필수 항목이므로 연구비 정보를 사실대로 기재(없으면 그렇게 명시).
- [ ] (선택, 교정 단계) 철자 통일: Nature는 Oxford English Dictionary 철자를
      쓰며, 원고에 -ise/-ize가 섞여 있다(synchronisation / normalized). 게재
      확정 후 subeditor가 정리하는 항목이라 desk-reject 요인은 아님.
- [x] **커버레터 Nature용 재작성.** 증거 범위를 정직하게 기술하고 편집자에게
      범위 적합성을 직접 질문.
- [x] (이전 세션) 표·그림 폭 초과 0, 참고문헌 44편 실재·메타데이터 검증
      (날조 1건 교체 포함), 링크·데이터 가용성 실검증.

## 2. 저자가 직접 해야 하는 비실험 항목

- [ ] **Funding statement** — Nature 순서상 필수 항목. 연구비 정보는 저자만 알
      수 있어 비워 두었다(추측 기재 금지). 없으면 "This research received no
      specific funding." 등 사실대로 기재.
- [ ] **Presubmission enquiry** 발송 (권고, §0).
- [ ] 포털: article type, 추천/배제 리뷰어, ORCID·소속·이메일 최종 확인.
      Reporting Summary는 Nature 지침상 생명과학·행동/사회과학 논문 필수로
      명시되어 있으므로 본 논문은 해당 여부를 포털에서 확인.
- [ ] 코드·데이터 릴리스를 Zenodo 등에 예치하고 **DOI를 Data availability에 추가**.

## 3. Accept를 위한 필수 실험 TODO — 우선순위 (저자 실행 필요)

> 텍스트로 해결 불가. 측정 하네스는 이미 저장소에 있다
> (`code/experiments/{vllm,deepspeed,flexgen}_strategy_inversion.py`,
> 분석은 `analyze_prereg.py`에 고정). 각 항목은 사전등록된 성공 기준으로
> 판정하며, null 결과도 그대로 보고한다.

### P0 — Nature 편집자 단계를 넘기 위한 최소 조건

1. **상충하던 기존 결과의 해소 (Nature급 "귀결")** — 서로 다른 결론을 낸
   공개된 오프로딩/서빙 연구 2건 이상을 재현해, 동작점 (R_C, R_B)을 보고하면
   두 결론이 서로 다른 regime에 있어 모순이 아님을 보인다. 이것이 "측정
   규약이 분야의 재현성 문제를 푼다"는 주장의 직접 증거이며 R1·R4·R7의 핵심 방어.
2. **예측력 홀드아웃 시험 (H3)** — 실제 서빙 스택 ≥2개, 가속기 아키텍처 ≥2개,
   실제 모델(예: 8B·70B급 LLM)에서 (R_C, R_B)를 측정 전 계산해 최속 정책을
   예측하고, label-blind baseline 대비 정확도의 bootstrap CI 하한이 baseline을
   넘는지 보고.
3. **정책 순위 역전 (H4)** — 예측된 좌표(R_C=θ_C 또는 R_B=1)를 사이에 두고
   정책 쌍의 순위가 CI가 분리된 채 뒤집히는지.
4. **실제 규모와 폭** — 합성 matmul이 아닌 실제 prefill/decode, ≥2개 워크로드
   계열(자기회귀 LLM + 검색증강 또는 비전).

### P1 — 통계·측정 엄밀성

5. **가속기 재측정** — warm-up이 들어간 하네스로 재실행해 fully-resident
   artifact(R6) 제거 후 Table 2 갱신.
6. **다중 머신 복제** — 아키텍처당 독립 머신 2–3대, 모든 효과크기에 bootstrap
   CI, 방향성 예측에 대한 사전등록 검정.
7. **경계의 독립 검증** — 라벨 정의와 무관한 결과 지표(달성 speedup,
   marginal latency)가 R_B=1 부근에서 꺾이는지.

### P2 — 분야 밖 독자 설득력 강화

8. **에너지** — 레짐별 토큰당 에너지(NVML)를 측정해 서론의 에너지 동기와
   연결. Nature 독자층에 대한 파급을 보여 주는 가장 직접적인 경로.
9. **Raw 트레이스 공개** — 윈도우·연산 단위 이벤트 타임스탬프를 DOI로 예치.
10. **Extended Data** (최대 10개) — 전체 sweep, 민감도(θ_C ∈ {0.4, 0.5, 0.6}),
    프레임워크별 결과.

## 4. 최소 실행 세트

Nature 본 투고 전에: **P0-1 + P0-2 + P0-3 (≥2 아키텍처, 실제 모델) + P1-6**.
이 결과가 확보되면 원고의 중심 주장을 "측정 규약 제안"에서 "동작점 보고가
상충 결과를 해소하고 최적 정책을 예측한다"로 올릴 수 있고, 그때 제목·summary를
그 결과에 맞게 다시 쓴다(현재 제목은 결과가 없는 상태에 맞춰 의도적으로
보수적이다).

## 5. 역할 분담

- **어시스턴트:** 하네스·분석 유지보수, 확보된 실측의 표/그림/Extended
  Data/통계 통합, 결과에 맞춘 제목·summary·본문 재작성, 형식 점검.
- **저자:** 실제 가속기 실행, 기존 논문 재현 대상 선정, DOI 예치, funding
  statement, presubmission enquiry, 포털 제출.

> 어떤 편집 결정도 보장할 수 없다. 현재 원고는 증거 범위를 숨김없이 기술하고
> 있으며, Accept 가능성을 실질적으로 바꾸는 것은 §3의 실험이다.
