# 프롬프트 인젝션 탐지 · 결과 브리핑

영어 텍스트 입력을 DistilBERT로 이진 탐지하고, 공격 판정 시 별도로 학습한 DistilBERT로 여섯 유형을 출력한다. 두 모델의 토큰별 기여도는 Integrated Gradients로 분석했다.

| 실험 | 평가 대상 | 핵심 결과 |
|---|---|---|
| [Stage 1 이진 탐지](stage1_binary_detection.md) | NeurAlchemy Core Test 942건 | 로컬 재학습, 임계값 `0.50`에서 공격 F1 **96.34%**, Recall **95.29%**, 정상 오탐률 **3.59%** |
| [Stage 2 단독 분류](stage2_attack_classification.md) | PIAtlas Curated Test 699건 | 유형별 임계값에서 **Macro F1 0.8241**, **Micro F1 0.9089**. F3 난독화의 F1은 **0.5800** |
| 두 단계 통합 · 공격 | 교차 중복을 제외한 PIAtlas Test 698건 | 동일 입력에서 Macro F1이 **0.8241 → 0.8092**로 하락. 임계값 `0.50`에서 공격 **22건**이 유형 분류에 도달하지 못함 |
| 두 단계 통합 · 정상 | Core 정상 Test 390건 | 정상 오탐 **14건(3.59%)** 모두에 하나 이상의 공격 유형이 출력됨 |
| [IG 근거 정렬과 마스킹](integrated_gradients.md) | 유효 참조 근거 **1,329개 입력–유형 쌍** | Macro 토큰 AP **0.4654**, 무작위 **0.3040**. 같은 수를 가렸을 때 IG가 고른 토큰에서 유형 점수가 더 크게 하락 |

**1차 탐지의 오탐과 누락이 2차 유형 출력으로 이어졌다.** 영향은 F3에서 가장 컸고, Recall은 63.04%에서 52.17%로 내려갔다. IG의 참조 근거 정렬 개선 폭은 유형마다 달랐으며 F2와 F5에서 가장 컸다.

**해석 범위.** Stage 1의 중간 발표 수치와 최종 로컬 재학습 수치는 별도 실행이다. Curated Test에는 ASB 출처가 포함되지 않았으며, Adaptive와 다른 학습 seed에서의 일반화는 미평가 상태다. IG 점수는 LLM 참조 주석과의 정렬 및 MASK 치환 민감도를 보여준다.

[저장 결과 검산](../artifacts/overall/final-review/verification.json) · [대표 히트맵](../artifacts/overall/final-review/representative_heatmaps.html)
