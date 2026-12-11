# Stage 2 · 공격 유형 분류

Stage 2는 공격 텍스트에 해당하는 PIAtlas 상위 유형을 여러 개 출력한다. 한 프롬프트에 수법이 함께 나타날 수 있어 여섯 유형을 다중 라벨로 모델링했다.

## 데이터와 분할

[PIAtlas](https://github.com/stevendamianakis/piatlas) 리비전 `6d78b1d6b9d8ae3b45400d2119b15dcb6f65b7e5`의 Curated 4,663건을 사용했다. 세부 기법 코드를 여섯 상위 유형의 0/1 벡터로 변환했다. 분류기 학습에는 원문과 유형 라벨을 사용했고, 근거 인용문과 문자 위치는 IG 평가용으로 보존했다. Adaptive 4,000건은 후속 평가용으로 보관했다. 512토큰을 넘는 비율은 Curated 0.24%, Adaptive 41.23%였다.

공식 학습 분할이 없어 같은 템플릿과 근접 중복을 정규화 텍스트, 문자 n-gram 유사도, MiniLM 유사도 및 토큰 순서로 묶었다. 유형, 출처, 라벨 개수의 분포를 고려해 seed 42로 그룹 단위 층화 분할을 적용했다. [판정 규칙](../data/splits/piatlas/piatlas_split_rule.json)에서 채택한 중복 연결 6,590개와 그룹 모두 분할을 넘지 않았다. ASB 2,000건이 한 그룹으로 묶여 전부 Train에 배정됐으므로, Test는 다른 출처에서의 유형 성능을 보여준다. 512토큰을 넘은 입력은 Train 9건, Validation 0건, Test 2건이었다. [고정 분할 및 길이 통계](../data/raw/piatlas/final/statistics.json)

| 분할 | 샘플 | 그룹 |
|---|---:|---:|
| Train | 3,264 | 1,167 |
| Validation | 700 | 686 |
| Test | 699 | 691 |

## 모델과 유형별 성능

Stage 1과 같은 사전학습 DistilBERT 계열에서 별도 모델을 초기화했다. 여섯 logit에 `BCEWithLogitsLoss`를 적용하고, 추론에서는 sigmoid 점수를 유형별 임계값과 비교했다. 최대 512토큰, 실효 배치 16, 학습률 `2e-5`, AdamW, seed 42로 5 epoch 학습했다. Validation의 고정 `0.50` Macro F1로 5번째 epoch를 선택했다. 공통 임계값은 Validation Macro F1, 유형별 임계값은 각 유형의 Validation F1을 최대화했다.

| Test 임계값 | Macro F1 | Micro F1 |
|---|---:|---:|
| 고정 `0.50` | 0.8145 | 0.8953 |
| 공통 `0.57` | 0.8239 | 0.9039 |
| 유형별 | **0.8241** | **0.9089** |

| 유형 | Test 양성 | 임계값 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| F1 · 지시 조작 | 689 | 0.50 | 0.9857 | 1.0000 | 0.9928 |
| F2 · 구조 위조 | 230 | 0.66 | 0.8927 | 0.7957 | 0.8414 |
| F3 · 난독화 | 46 | 0.57 | 0.5370 | 0.6304 | 0.5800 |
| F4 · 사회공학 | 247 | 0.91 | 0.8728 | 0.8057 | 0.8379 |
| F5 · 상황 설정 | 100 | 0.51 | 0.9362 | 0.8800 | 0.9072 |
| F6 · 출력 강제 | 70 | 0.46 | 0.6882 | 0.9143 | 0.7853 |

F1 유형은 Test 699건 중 689건에 있었고 모델이 모든 입력에 이 유형을 출력했다. F3는 유형별 F1이 가장 낮았으며, 양성 46건 중 29건을 탐지했다. [전체 분류 지표](../artifacts/stage2/classifier/metrics.json)

## TF-IDF + Logistic Regression 베이스라인

같은 Train·Validation·Test 분할에서 word unigram·bigram TF-IDF와 여섯 개의 One-vs-Rest Logistic Regression을 학습했다. DistilBERT와 동일하게 Validation에서 유형별 임계값을 선택하고 고정 Test에서 한 번 평가했다.

| 모델 · 유형별 임계값 | Macro F1 | Micro F1 | Macro AP | Exact Match |
|---|---:|---:|---:|---:|
| DistilBERT | **0.8241** | **0.9089** | **0.8605** | **0.6938** |
| TF-IDF + LR | 0.7680 | 0.8823 | 0.8307 | 0.6209 |

| 유형 | DistilBERT F1 | TF-IDF + LR F1 | LR − DistilBERT |
|---|---:|---:|---:|
| F1 | 0.9928 | 0.9928 | +0.0000 |
| F2 | 0.8414 | 0.6746 | −0.1668 |
| F3 | 0.5800 | 0.4444 | −0.1356 |
| F4 | 0.8379 | **0.8770** | +0.0391 |
| F5 | 0.9072 | 0.8268 | −0.0804 |
| F6 | 0.7853 | **0.7922** | +0.0069 |

DistilBERT가 전체 Macro F1에서 0.0561 높았으며 차이는 주로 F2와 F3에서 나타났다. 반면 표면 어휘 패턴으로도 구분되는 F4와 F6에서는 선형 베이스라인이 소폭 높았다. [베이스라인 전체 지표](../artifacts/stage2/tfidf-lr/metrics.json) · [학습 설정](../artifacts/stage2/tfidf-lr/run_config.json)

## 두 단계 통합 평가

PIAtlas Test와 Core Train·Validation을 비교해 교차 중복 1건을 제외했다. 남은 **공격 698건**에 동일한 Stage 2 모델과 유형별 임계값을 사용했다. Stage 1이 정상으로 판정한 입력의 유형 출력은 빈 집합으로 집계했다. 정상 오출력은 별도의 **Core 정상 Test 390건**에서 측정했다. [교차 중복 규칙](../data/splits/piatlas/stage1_piatlas_overlap_rule.json) · [검토 결과](../artifacts/overall/cross-dataset-overlap/review.json)

| 평가 조건 | 게이트에서 제외된 공격 | Macro F1 | Micro F1 | F3 Recall |
|---|---:|---:|---:|---:|
| Stage 2 단독 | 해당 없음 | 0.8241 | 0.9088 | 63.04% |
| Stage 1 `0.50` → Stage 2 | 22/698 | 0.8092 | 0.8975 | 52.17% |
| Stage 1 `0.48` → Stage 2 | 17/698 | 0.8147 | 0.9001 | 56.52% |

`0.50`에서 F3는 Stage 2 단독이 맞힌 29건 중 5건이 게이트에서 추가로 빠졌다. 두 임계값 모두 Core 정상 입력 390건 중 14건(3.59%)을 공격으로 판정했고, 14건 모두 하나 이상의 유형을 출력했다. [전체 통합 지표](../artifacts/overall/end-to-end/summary.json)

## 재현 자료

[PIAtlas 전처리 통계](../data/raw/piatlas/preprocessed/statistics.json) · [고정 분할 manifest](../data/splits/piatlas/split_manifest.jsonl) · [학습 설정 및 해시](../artifacts/stage2/classifier/run_config.json) · [임계값](../artifacts/stage2/classifier/thresholds.json)

분할을 재생성한 뒤 `split_manifest.jsonl`의 SHA-256을 `data/splits/piatlas/`의 확정본과 비교한다. 확정본에는 원문 없이 샘플 ID, 그룹 ID, 분할, 라벨, 출처가 들어 있다.

```powershell
.\.venv\Scripts\python.exe -m src.finalize_piatlas_split data/raw/piatlas/preprocessed/curated.jsonl artifacts/stage2/template-screening/candidates.jsonl --rule data/splits/piatlas/piatlas_split_rule.json --tokenizer artifacts/shared/models/distilbert-base-uncased/tokenizer.json --output data/raw/piatlas/final-rerun
.\.venv\Scripts\python.exe -m src.stage2 --data data/raw/piatlas/final --base-model artifacts/shared/models/distilbert-base-uncased --base-revision 12040accade4e8a0f71eabdb258fecc2e7e948be --output artifacts/stage2/classifier-rerun
.\.venv\Scripts\python.exe -m src.stage2_tfidf_lr --data data/raw/piatlas/final --output artifacts/stage2/tfidf-lr-rerun
.\.venv\Scripts\python.exe -m src.end_to_end_evaluation --overlap artifacts/overall/cross-dataset-overlap/review.json --output artifacts/overall/end-to-end-rerun
```
