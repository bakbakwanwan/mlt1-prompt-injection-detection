# 프롬프트 인젝션 탐지 · 결과 브리핑

영어 단일 입력에서 직접 공격을 탐지하고, 공격으로 판정하면 PIAtlas의 여섯 유형을 다중 라벨로 분류한다. 두 DistilBERT 모델의 판단 근거는 Integrated Gradients(IG)로 분석했다.

## 단독 실험

| 실험 | 평가 대상 | 결과 |
|---|---|---|
| [Stage 1 DistilBERT · 대표 0.50](stage1_binary_detection.md) | Core Test 942건 | Precision 97.41%, Recall 95.29%, F1 **96.34%**, FPR 3.59% |
| Stage 1 DistilBERT · Validation 선정 0.48 | 같은 942건 | Precision 97.42%, Recall 95.65%, F1 **96.53%**, FPR 3.59% |
| [Stage 2 DistilBERT](stage2_attack_classification.md) | Curated Test 699건 | Macro F1 **0.8241**, Micro F1 **0.9089** |
| Stage 2 TF-IDF + LR | 같은 699건 | Macro F1 **0.7680**, Micro F1 **0.8823** |

최종 발표 이진 비교표의 `0.48` 표기는 `0.50`으로 정정한다. 표의 수치는 로컬 재학습 모델의 `fixed_0.5` 결과와 일치한다. Stage 1의 TF-IDF + LR 및 ProtectAI v2는 중간 발표의 인용값이며 로컬 재현 기록이 없다. Stage 2의 두 모델은 각각 Validation에서 정한 유형별 임계값을 사용했다.

## End-to-End 대표 결과 · Stage 1 임계값 0.48

Core Train·Validation과 교차 중복된 PIAtlas Test 1건을 제외했다. 아래 세 행은 동일한 **공격 698건**을 평가했다. Stage 1에서 놓친 공격은 유형을 하나도 출력하지 않은 것으로 집계했다.

| 조건 | Stage 1 공격 누락 | Macro F1 | Micro F1 | F3 Recall |
|---|---:|---:|---:|---:|
| Stage 2 단독 | 해당 없음 | 0.8241 | 0.9088 | 63.04% |
| **통합 0.48 · 대표** | **17건** | **0.8147** | **0.9001** | **56.52%** |
| 통합 0.50 · 비교 | 22건 | 0.8092 | 0.8975 | 52.17% |

대표 조건에서 F3 난독화 탐지 건수는 46건 중 29건에서 26건으로 줄었다. 별도의 **Core 정상 Test 390건**에서는 두 임계값 모두 **14건(3.59%)**을 공격으로 오탐했고, 이 14건 모두에 하나 이상의 유형을 출력했다. 정상 표본은 위 유형 F1 계산에서 제외했다.

## [근거 분석](integrated_gradients.md)

참조 근거가 유효한 1,329개 입력–유형 쌍에서 IG Macro AP는 **0.4654**, 무작위 Macro AP는 **0.3040**이었다. 차이는 **+0.1614**로 F2와 F5에서 가장 컸다. 5·10·20·30% 마스킹 조건 모두 같은 수의 토큰을 가렸을 때 IG, 참조 근거, 무작위 순으로 유형 logit의 Macro 평균 감소량이 컸다.

Curated Test에는 ASB 출처가 없다. Adaptive와 다른 학습 seed에서의 일반화는 평가하지 않았다. IG 평가는 LLM 참조 주석과의 일치도와 MASK 치환에 대한 민감도를 측정한다.

[실행 및 검산 절차](../RUN_GUIDE.md) · [코드 구성](../CODE_MAP.md)
