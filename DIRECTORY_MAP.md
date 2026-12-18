# 프로젝트 디렉토리 맵

경로는 저장소 루트 기준입니다. [실행 가이드](RUN_GUIDE.md)에서 최종 실험에 필요한 파일과 생성 순서를 확인할 수 있습니다. Python 파일별 역할은 [CODE_MAP.md](CODE_MAP.md), 실험 결과는 [결과 브리핑](reports/results_briefing.md)에 정리되어 있습니다.

## 코드와 문서

- `src/` — 데이터 다운로드, 모델 학습, 추론 및 실험 실행 코드.
  - `src/data_preparation/` — PIAtlas 전처리, 템플릿 그룹 분할 및 데이터셋 교차 중복 검사.
  - `src/evaluation/` — 참조 근거 정렬, 마스킹 민감도 및 두 단계 통합 평가.
  - `src/interpretability/` — Integrated Gradients 계산, 수치 검증 및 이진 탐지 사례 분석.
  - `src/reporting/` — 저장된 결과의 독립 검산 및 대표 히트맵 생성.
- `tests/` — IG, 평가 지표 및 기존 모듈 경로 호환성 테스트.
- `reports/` — Stage 1, Stage 2, IG 보고서와 결과 브리핑.

## 데이터와 분할

- `data/` — 원본·학습 입력 데이터와 버전 관리할 분할 정의.
  - `data/raw/` — 다운로드한 원본, 초기 모델 파일 및 원문을 포함한 학습 입력을 보관하는 Git 제외 경로.
    - `data/raw/bipia_gpt/` — BIPIA-GPT 데이터와 메타데이터. `train/`에 학습용 Arrow 파일을 저장.
    - `data/raw/mirza_akhi/` — Mirza Akhi 프롬프트 인젝션 데이터의 원본 CSV.
    - `data/raw/models/` — 다운로드 스크립트가 받는 모델 리소스. `distilbert/`는 기본 모델 경로.
    - `data/raw/neuralchemy_core/` — Stage 1에 사용한 Core 원본. `train/`, `validation/`, `test/`는 공식 분할.
    - `data/raw/neuralchemy_full/` — 별도로 내려받은 Full 원본과 공식 `train/`, `validation/`, `test/` 분할.
    - `data/raw/piatlas/` — PIAtlas 원본, 전처리 데이터, 확정 학습 입력 및 이전 분할 사본.
      - `data/raw/piatlas/source/` — 전처리가 읽는 PIAtlas v4 원본과 근거 주석.
      - `data/raw/piatlas/preprocessed/` — Curated·Adaptive 전처리본, 초기 분할 기록 및 통계.
      - `data/raw/piatlas/final/` — Stage 2가 읽는 확정 Curated 입력, 실행용 manifest 및 통계.
      - `data/raw/piatlas/archive/` — 이전 분할(`split-v1/`)과 최종 분할 재현 검증본(`split-reprocheck/`).
  - `data/splits/` — 재현을 위해 버전 관리하는 분할 규칙과 샘플 배정.
    - `data/splits/piatlas/` — Curated 분할 규칙, 교차 중복 판정 규칙, 원문 없는 최종 manifest.
  - `data/processed/` — 현재 비어 있는 이전 전처리 경로.

## 실험 산출물

- `artifacts/` — 체크포인트, 예측, 지표, 시각화 등 Git에서 제외하는 실행 산출물.
  - `artifacts/stage1/` — 이진 탐지 실험 결과.
    - `artifacts/stage1/core-reproduction/` — Core 재학습 설정, 예측, 임계값과 지표. `core_csv/`는 실행용 CSV, `distilbert/`는 재학습 체크포인트.
  - `artifacts/stage2/` — 여섯 유형 다중 라벨 분류 실험 결과.
    - `artifacts/stage2/classifier/` — PR 곡선, 예측, 임계값과 지표. `checkpoint/`에 학습된 모델을 저장.
    - `artifacts/stage2/tfidf-lr/` — 같은 고정 분할에서 학습한 비교 모델 `model.joblib`, 설정, 임계값, 예측과 지표.
    - `artifacts/stage2/template-screening/` — PIAtlas 최종 분할을 만들 때 사용하는 유사 템플릿 후보.
  - `artifacts/ig/` — 모델 판단에 대한 토큰 기여도와 설명 평가 결과.
    - `artifacts/ig/numerical-validation/` — IG 적분 단계별 수치 검증 결과.
    - `artifacts/ig/binary-attribution/` — Stage 1 탐지 사례의 토큰 기여도와 히트맵.
    - `artifacts/ig/evidence-pilot/` — Validation 입력으로 수행한 유형별 근거 정렬 파일럿.
    - `artifacts/ig/evidence-test/` — Test 입력에서의 참조 근거, 토큰 순위 지표와 유형별 히트맵.
    - `artifacts/ig/faithfulness/` — 토큰 마스킹 전후의 점수 변화, 비교 지표와 곡선.
  - `artifacts/overall/` — 두 단계에 걸친 평가와 프로젝트 전체 검산 결과.
    - `artifacts/overall/cross-dataset-overlap/` — Core와 PIAtlas 사이의 중복 후보 및 판정 결과.
    - `artifacts/overall/end-to-end/` — 두 단계 통합 예측과 공격·정상 평가 지표.
    - `artifacts/overall/final-review/` — 최종 검산 결과, 대표 히트맵 및 사례 선정 근거.
  - `artifacts/shared/` — 여러 실험에서 함께 사용하는 리소스.
    - `artifacts/shared/models/` — 분류 학습용 `distilbert-base-uncased/`와 템플릿 유사도 계산용 `all-MiniLM-L6-v2/`.
  - `artifacts/archive/` — 이전 실행에서 보존한 검증 산출물.
    - `artifacts/archive/layout-check/` — 이전 구조의 검산 결과, `gallery/`와 통합 재실행 결과(`task09/`, `task09-final/`).
