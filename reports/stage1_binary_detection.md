# Stage 1 · 프롬프트 인젝션 이진 탐지

Stage 1은 영어 입력 텍스트 한 건을 정상(`BENIGN`) 또는 공격(`ATTACK`)으로 분류한다. 공격으로 판정된 입력은 Stage 2 유형 분류로 전달한다.

## 데이터와 모델

NeurAlchemy Prompt-injection-dataset의 **Core** 구성 6,274건과 공식 분할을 사용했다. 증강 데이터는 포함하지 않았다. 분할 간 정규화 텍스트와 `group_id`의 일치 건수는 각각 0건이었다.

| 분할 | 정상 | 공격 | 전체 |
|---|---:|---:|---:|
| Train | 1,741 | 2,650 | 4,391 |
| Validation | 407 | 534 | 941 |
| Test | 390 | 552 | 942 |

문맥을 반영하는 비교적 가벼운 인코더로 `distilbert-base-uncased`를 선택했다. 이진 분류 헤드를 교차 엔트로피로 학습하고, 두 logit의 softmax에서 공격 점수를 구했다. 256토큰, 배치 8, 학습률 `2e-5`, AdamW, seed 42로 3 epoch 학습했다. `0.50`에서 Validation 공격 F1이 가장 높았던 2번째 epoch를 선택했다. 256토큰을 넘는 입력은 잘랐으며 Test의 3.18%가 이에 해당했다.

## 평가 결과

공격을 양성으로 두고 Precision, Recall, F1과 정상 오탐률(FPR)을 계산했다. `0.50`을 주 조건으로 사용했다. 보조 조건 `0.48`은 Validation에서 공격 F1을 최대화한 값이며, 두 임계값을 고정한 뒤 Test에 적용했다.

| 실행 | 임계값 | Precision | Recall | F1 | FPR | 정상 오탐 | 공격 누락 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 중간 발표 · TF-IDF + LR | 0.50 | 93.14% | 98.37% | 95.68% | 10.26% | 40 | 9 |
| 중간 발표 · ProtectAI v2 | 0.50 | 97.75% | 86.41% | 91.73% | 2.82% | 11 | 75 |
| 중간 발표 · DistilBERT | 0.50 | 95.56% | 97.46% | 96.50% | 6.41% | 25 | 14 |
| 로컬 재학습 · DistilBERT | 0.50 | 97.41% | 95.29% | 96.34% | 3.59% | 14 | 26 |
| 로컬 재학습 · DistilBERT | 0.48 | 97.42% | 95.65% | 96.53% | 3.59% | 14 | 24 |

중간 발표 세 행은 `Prompt_Injection_중간발표 (3).pptx`의 이진 탐지 비교표(31장)를 옮겼다. 단어 기반 기준선(TF-IDF + LR)과 공개 탐지 모델(ProtectAI v2)의 오류 건수는 발표 비율과 Test 라벨 수로 역산했다. 로컬 실행은 공식 Core 분할과 기존 학습 함수로 DistilBERT를 독립적으로 재학습했다. 발표 당시 체크포인트와 세부 실행 기록의 부재로 두 실행의 차이는 원인을 특정할 수 없다. 통합 평가와 이진 IG는 로컬 체크포인트를 사용했다.

## 재현 자료

모델 리비전과 실행 환경은 [학습 설정](../artifacts/stage1/core-reproduction/run_config.json), 원본 Arrow와 변환 CSV 해시는 [데이터 기록](../artifacts/stage1/core-reproduction/dataset.json)에 있다. [임계값 탐색](../artifacts/stage1/core-reproduction/thresholds.json) · [저장 지표](../artifacts/stage1/core-reproduction/metrics.json) · [Test 예측](../artifacts/stage1/core-reproduction/test_predictions.jsonl)

```powershell
.\.venv\Scripts\python.exe -m src.reproduce_stage1 --output artifacts/stage1/core-rerun
```
