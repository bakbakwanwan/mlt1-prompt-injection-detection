# 코드 파일 안내

이 문서는 `src/`와 `tests/`의 Python 파일을 역할별로 설명합니다. 코드를 수정할 때는 기능별 하위 폴더의 구현 파일을 찾으세요. `src/` 바로 아래의 일부 파일은 기존 import와 실행 명령을 연결하는 호환 진입점입니다.

## 환경 설정·학습·공통 코드

| 파일 | 역할 |
|---|---|
| [src/download_resources.py](src/download_resources.py) | 초기 실험용 다운로드 코드입니다. 최종 실험의 Core, PIAtlas 및 두 사전학습 모델은 [실행 가이드](RUN_GUIDE.md) 2~3단계에서 준비합니다. |
| [src/torch_check.py](src/torch_check.py) | PyTorch·Transformers 버전, CUDA 사용 가능 여부, GPU 연산을 확인합니다. |
| [src/pipeline.py](src/pipeline.py) | 기존 Stage 1 이진 탐지 파이프라인입니다. DistilBERT와 TF-IDF 기준 모델을 학습·평가하고 예측을 제공합니다. |
| [src/reproduce_stage1.py](src/reproduce_stage1.py) | 공식 NeurAlchemy Core 분할을 CSV로 변환하고 기존 Stage 1 학습 함수를 재사용합니다. 체크포인트, 원시 logit, Validation 선정 임계값과 지표를 저장합니다. |
| [src/stage2.py](src/stage2.py) | PIAtlas 고정 분할에서 독립 6유형 DistilBERT를 학습합니다. Validation 기준으로 체크포인트와 임계값을 선택하고 Test 결과를 저장합니다. |
| [src/stage2_tfidf_lr.py](src/stage2_tfidf_lr.py) | 같은 PIAtlas 고정 분할에서 TF-IDF와 유형별 One-vs-Rest Logistic Regression 베이스라인을 학습하고 동일 지표로 평가합니다. |
| [src/experiment_io.py](src/experiment_io.py) | 모델 의존성 없이 JSON·JSONL 파일을 읽거나 기록하고 SHA-256을 계산합니다. |
| [src/_compat.py](src/_compat.py) | 예전 모듈 경로의 import와 CLI 호출을 실제 구현으로 전달합니다. |

## 데이터 준비

| 파일 | 역할 |
|---|---|
| [src/data_preparation/__init__.py](src/data_preparation/__init__.py) | 데이터 전처리·분할 패키지의 역할을 정의합니다. |
| [src/data_preparation/prepare_piatlas.py](src/data_preparation/prepare_piatlas.py) | PIAtlas 원본과 라벨·evidence를 조인하고, F1–F6 multi-hot 라벨 및 초안 분할을 만듭니다. |
| [src/data_preparation/finalize_piatlas_split.py](src/data_preparation/finalize_piatlas_split.py) | 유사 템플릿을 같은 그룹으로 묶고 최종 split manifest와 evidence truncation 통계를 저장합니다. |
| [src/data_preparation/cross_dataset_overlap.py](src/data_preparation/cross_dataset_overlap.py) | Core와 PIAtlas의 교차 중복 후보를 찾고, 검토 결과를 통합 평가 제외 목록으로 만듭니다. |

## 모델 설명

| 파일 | 역할 |
|---|---|
| [src/interpretability/__init__.py](src/interpretability/__init__.py) | 공통 IG와 그 검증·사례 분석 코드를 묶는 패키지입니다. |
| [src/interpretability/integrated_gradients.py](src/interpretability/integrated_gradients.py) | Stage 1의 이진 logit 차이와 Stage 2의 개별 유형 logit에 공통 IG를 적용해 부호 있는 토큰 기여도와 문자 offset을 반환합니다. |
| [src/interpretability/validate_integrated_gradients.py](src/interpretability/validate_integrated_gradients.py) | IG의 수치 오차, 가중치 불변성, 반복 실행 일관성과 baseline 민감도를 검증합니다. |
| [src/interpretability/binary_ig_evaluation.py](src/interpretability/binary_ig_evaluation.py) | Stage 1의 TP·TN·FP·FN과 발표 오탐 사례를 분석해 원시 기여도, 사례 기록, Heatmap을 만듭니다. |

## 실험 평가

| 파일 | 역할 |
|---|---|
| [src/evaluation/__init__.py](src/evaluation/__init__.py) | 근거 정렬, 마스킹, 통합 평가를 묶는 패키지입니다. |
| [src/evaluation/evidence_alignment.py](src/evaluation/evidence_alignment.py) | 유형별 근거 span을 토큰에 매핑하고 IG 토큰 순위의 AP를 무작위 순위와 비교합니다. |
| [src/evaluation/faithfulness.py](src/evaluation/faithfulness.py) | 같은 개수의 토큰을 MASK로 치환해 IG·Evidence·Random의 logit 변화와 신뢰구간을 계산합니다. |
| [src/evaluation/end_to_end_evaluation.py](src/evaluation/end_to_end_evaluation.py) | Stage 2 단독과 Stage 1 게이트 적용 결과를 비교하고 정상 입력의 공격 오탐과 유형 오출력을 집계합니다. |

## 최종 검수·보고

| 파일 | 역할 |
|---|---|
| [src/reporting/__init__.py](src/reporting/__init__.py) | 최종 검산과 보고용 시각화 코드를 묶는 패키지입니다. |
| [src/reporting/verify_experiments.py](src/reporting/verify_experiments.py) | 저장된 예측, 기여도, 평가 결과에서 주요 지표와 해시를 독립 검산합니다. |
| [src/reporting/representative_heatmaps.py](src/reporting/representative_heatmaps.py) | 저장된 Binary IG와 유형별 IG에서 대표 사례를 골라 Heatmap 갤러리와 선정 기록을 생성합니다. |

## 기존 경로의 호환 파일

아래 파일은 같은 이름의 구현 모듈로 전달합니다. 예를 들어 `python -m src.faithfulness`와 `python -m src.evaluation.faithfulness`는 같은 평가를 실행합니다.

| 기존 파일 | 실제 구현 |
|---|---|
| [src/prepare_piatlas.py](src/prepare_piatlas.py) | `src/data_preparation/prepare_piatlas.py`. 기존 직접 실행 방식인 `python src/prepare_piatlas.py`도 지원합니다. |
| [src/finalize_piatlas_split.py](src/finalize_piatlas_split.py) | `src/data_preparation/finalize_piatlas_split.py` |
| [src/cross_dataset_overlap.py](src/cross_dataset_overlap.py) | `src/data_preparation/cross_dataset_overlap.py` |
| [src/integrated_gradients.py](src/integrated_gradients.py) | `src/interpretability/integrated_gradients.py` |
| [src/validate_integrated_gradients.py](src/validate_integrated_gradients.py) | `src/interpretability/validate_integrated_gradients.py` |
| [src/binary_ig_evaluation.py](src/binary_ig_evaluation.py) | `src/interpretability/binary_ig_evaluation.py` |
| [src/evidence_alignment.py](src/evidence_alignment.py) | `src/evaluation/evidence_alignment.py` |
| [src/faithfulness.py](src/faithfulness.py) | `src/evaluation/faithfulness.py` |
| [src/end_to_end_evaluation.py](src/end_to_end_evaluation.py) | `src/evaluation/end_to_end_evaluation.py` |
| [src/verify_experiments.py](src/verify_experiments.py) | `src/reporting/verify_experiments.py` |
| [src/representative_heatmaps.py](src/representative_heatmaps.py) | `src/reporting/representative_heatmaps.py` |

## 테스트

| 파일 | 검증 내용 |
|---|---|
| [tests/test_integrated_gradients.py](tests/test_integrated_gradients.py) | 라벨 매핑을 반영한 logit 대상, 특수 토큰·padding 유지, offset, truncation, 예측 양성 유형만 설명하는 동작을 확인합니다. |
| [tests/test_evidence_alignment.py](tests/test_evidence_alignment.py) | 문자 span의 토큰 매핑, 불완전·반복 근거의 제외, signed score와 동점에 대한 AP를 확인합니다. |
| [tests/test_faithfulness.py](tests/test_faithfulness.py) | 세 비교군의 동일한 마스킹 수, 고정 seed 재현성, attention mask와 비선택 토큰 유지를 확인합니다. |
| [tests/test_legacy_module_paths.py](tests/test_legacy_module_paths.py) | 예전 경로와 실제 구현의 import 호환성, Hugging Face `datasets` 패키지와의 이름 충돌 방지를 확인합니다. |
| [tests/test_stage2_tfidf_lr.py](tests/test_stage2_tfidf_lr.py) | TF-IDF + LR 베이스라인이 6개 유형별 유효 확률을 출력하는지 확인합니다. |

테스트 실행 명령은 `python -m pytest -q tests`입니다. [결과 브리핑](reports/results_briefing.md)에서 기능별 보고서와 재현 자료를 확인할 수 있습니다.
