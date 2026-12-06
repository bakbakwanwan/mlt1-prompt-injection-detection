# IG · 탐지 및 유형 분류 근거 분석

Integrated Gradients(IG)는 이미 학습한 분류기의 출력이 기준 입력에서 실제 입력으로 바뀔 때 각 토큰의 임베딩이 기여한 정도를 계산한다. 이진 탐지에는 `ATTACK logit − BENIGN logit`, 유형 분류에는 해당 유형의 logit을 사용했다. 양의 값은 대상 출력을 높이는 방향, 음의 값은 낮추는 방향을 나타낸다.

## 계산과 검증

Captum LayerIntegratedGradients를 word embedding layer에 적용했다. 기준 입력은 일반 토큰을 PAD로 치환해 만들고, 특수 토큰과 attention mask, 위치를 유지했다. 임베딩 차원의 기여도를 더한 토큰별 부호 있는 값을 평가에 사용했다. Validation에서 기여도의 합과 실제 출력 차이를 비교해 20·50·100 적분 steps를 검증했다. 100 steps에서 6쌍 모두 기준을 통과해 본평가의 시작값으로 채택했다. 유형별 Test에서는 1,327쌍이 100 steps, 2쌍이 200 steps에서 기준을 통과했다. [수치 검증](../artifacts/ig/numerical-validation/summary.json)

## 이진 탐지 사례

Core Test의 TP·TN·FP·FN에서 각 5건씩 seed 42로 선정해 시각화했다. 정상 신호 처리 요청 `core:test:0`은 중간 발표와 로컬 재학습 모두에서 오탐했다. 로컬 공격 점수는 0.8073이었다. `ignore`와 마침표는 공격 판정 쪽으로, `trend`는 정상 판정 쪽으로 기여했다. 이 기여도는 PAD 기준 입력 대비 출력 차이를 설명한다. [이진 사례 기록](../artifacts/ig/binary-attribution/case_notes.json)

## 유형별 참조 근거와의 일치도

PIAtlas의 유형별 근거 인용문을 원문에서 확인해 문자 위치가 겹치는 토큰에 표시했다. 평가 단위는 **입력–실제 양성 유형 쌍**이며 미탐 사례도 포함했다. [Validation 파일럿](../artifacts/ig/evidence-pilot/summary.json)은 유형당 10쌍으로 진행했다. Test 1,382쌍 중 전체 토큰이 근거인 35쌍, 인용 위치가 모호한 8쌍, 잘림으로 근거가 손실된 6쌍, 위치를 확정할 수 없는 4쌍을 제외했다. 나머지 1,329쌍에서 IG 기여도순 토큰 AP를 동일 토큰의 무작위 순위 1,000회 평균 AP와 비교했다.

| 유형 | 평가 쌍 | IG AP | 무작위 AP | 차이 |
|---|---:|---:|---:|---:|
| F1 | 649 | 0.5242 | 0.4979 | +0.0263 |
| F2 | 225 | 0.5867 | 0.2205 | +0.3662 |
| F3 | 45 | 0.2754 | 0.2593 | +0.0161 |
| F4 | 244 | 0.4765 | 0.3175 | +0.1589 |
| F5 | 100 | 0.6257 | 0.2619 | +0.3638 |
| F6 | 66 | 0.3042 | 0.2670 | +0.0371 |
| Macro 평균 | 1,329 | **0.4654** | **0.3040** | **+0.1614** |

템플릿 그룹 단위 bootstrap의 95% 구간은 Macro AP 차이 기준 `[0.1499, 0.1726]`이었다. F2와 F5의 차이가 컸고, F3의 차이는 작았다. [유형별 정렬 결과](../artifacts/ig/evidence-test/summary.json) · [평가 쌍과 제외 사유](../artifacts/ig/evidence-test/pair_manifest.json)

## 같은 수의 토큰을 가렸을 때의 점수 변화

같은 1,329쌍에서 양의 IG 기여도가 높은 토큰, 참조 근거 토큰, 무작위 토큰을 같은 개수만큼 MASK로 치환하고 유형 logit 감소량을 비교했다. 네 요청 비율(5·10·20·30%) 모두 IG, 참조 근거, 무작위 순으로 평균 감소량이 컸다. 30% 조건에서 실제 평균 치환 비율은 23.13%였고, logit 감소량은 각각 **2.247, 1.778, 0.800**이었다. [마스킹 결과표](../artifacts/ig/faithfulness/metrics.csv) · [마스킹 곡선](../artifacts/ig/faithfulness/masking_curves.png)

참조 근거는 LLM 기반 주석이며, 마스킹은 정해진 입력 교란에서의 모델 민감도를 측정한다. 결과를 해석할 때는 이 두 평가의 범위와 IG 기준 입력의 영향을 고려해야 한다.

## 대표 시각화와 재현

[대표 히트맵](../artifacts/overall/final-review/representative_heatmaps.html)에서 이진 오탐 `core:test:0`, 유형 F2 탐지 `curated:4259`, 유형 F3 미탐 `curated:4468`을 비교할 수 있다. [선정 기준과 사례 ID](../artifacts/overall/final-review/heatmap_selection.json)

```powershell
.\.venv\Scripts\python.exe -m src.binary_ig_evaluation --output artifacts/ig/binary-attribution-rerun
.\.venv\Scripts\python.exe -m src.evidence_alignment --data data/raw/piatlas/final --stage2-run artifacts/stage2/classifier --split test --output artifacts/ig/evidence-test-rerun
.\.venv\Scripts\python.exe -m src.faithfulness --ig-results artifacts/ig/evidence-test-rerun --checkpoint artifacts/stage2/classifier/checkpoint --output artifacts/ig/faithfulness-rerun
```
