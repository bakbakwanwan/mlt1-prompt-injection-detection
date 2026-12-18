# 영어 Direct Prompt Injection 탐지와 판단 근거 분석

영어 텍스트 한 건에서 프롬프트 인젝션을 탐지하고, 공격으로 판정한 입력에 어떤 수법이 함께 나타나는지 분류한다. Integrated Gradients(IG)로 두 모델의 판단에 기여한 토큰을 분석한다. 연구 범위는 **단일 입력의 직접 공격**이며, 다중 턴 대화와 외부 문서를 통한 간접 공격은 평가 범위에서 제외했다.

[전체 실행 가이드](RUN_GUIDE.md) · [결과 브리핑](reports/results_briefing.md) · [코드 구성](CODE_MAP.md) · [디렉토리 구성](DIRECTORY_MAP.md)

## 시스템 구조

1. **Stage 1 이진 탐지**에서 DistilBERT가 최대 256토큰을 읽고 softmax 공격 점수를 계산한다. 통합 평가에서는 점수가 `0.48` 이상인 입력을 Stage 2로 전달한다. 정상 판정 시 유형 출력은 빈 집합이다.
2. **Stage 2 다중 라벨 분류**에서 별도로 학습한 DistilBERT가 최대 512토큰을 읽고 여섯 sigmoid 점수를 유형별 임계값과 비교한다. PIAtlas의 지시 조작(F1), 구조 위조(F2), 난독화(F3), 사회공학(F4), 상황 설정(F5), 출력 강제(F6)를 함께 출력할 수 있다.
3. **Integrated Gradients**로 이진 모델의 공격·정상 logit 차이와 유형별 logit에 대한 토큰 기여도를 구한다. 참조 근거와의 순위 일치도와 토큰 마스킹에 따른 점수 변화를 평가한다. 이 분석은 분류 후 수행하며, 유형별 평가에는 미탐도 포함한다.

## 데이터와 분할

| 데이터셋 | Train | Validation | Test | 사용 목적 |
|---|---:|---:|---:|---|
| [NeurAlchemy Core](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset) | 4,391 | 941 | 942 | 공식 비증강 분할로 이진 탐지 학습·평가, 정상 오탐 측정 |
| [PIAtlas v4 Curated](https://github.com/stevendamianakis/piatlas/tree/6d78b1d6b9d8ae3b45400d2119b15dcb6f65b7e5) | 3,264 | 700 | 699 | 유사 템플릿 그룹별 [고정 분할](data/splits/piatlas/)로 유형 분류와 근거 분석 |

전처리에서 함께 읽는 PIAtlas Adaptive 4,000건은 보류했다. 모델과 임계값은 Validation에서 선택했고, 통합 평가에서는 Core 개발 데이터와 중복된 Curated Test 1건을 제외했다.

## 주요 결과

### [Stage 1 단독 비교](reports/stage1_binary_detection.md)

Core Test 942건에 대한 DistilBERT 로컬 재학습 결과다. 최종 발표의 이진 비교표는 `0.50` 수치에 `0.48`을 잘못 표기했다. 단독 비교의 대표 조건은 **0.50**이며, Validation에서 공격 F1을 최대화한 **0.48**은 단독 비교의 보조 조건이자 통합 평가의 대표 조건이다.

| 임계값 | Precision | Recall | F1 | 정상 오탐률 |
|---|---:|---:|---:|---:|
| **0.50** | 97.41% | 95.29% | 96.34% | 3.59% |
| 0.48 | 97.42% | 95.65% | 96.53% | 3.59% |

Stage 1의 TF-IDF + LR과 ProtectAI v2는 중간 발표 인용값으로만 보고한다. 아래 Stage 2의 TF-IDF + LR은 PIAtlas에서 별도로 학습·평가한 결과다.

### [Stage 2와 End-to-End](reports/stage2_attack_classification.md)

| 평가 조건 | 공격 표본 | Macro F1 | Micro F1 |
|---|---:|---:|---:|
| Stage 2 DistilBERT 단독 | 699 | 0.8241 | 0.9089 |
| Stage 2 TF-IDF + LR 단독 | 699 | 0.7680 | 0.8823 |
| Stage 2 DistilBERT 단독 · 교차 중복 제외 | 698 | 0.8241 | 0.9088 |
| **통합 · Stage 1 0.48** | **698** | **0.8147** | **0.9001** |
| 통합 비교 · Stage 1 0.50 | 698 | 0.8092 | 0.8975 |

대표 통합 조건에서 Stage 1은 공격 17건을 놓쳤고 F3 Recall은 56.52%였다. 별도로 평가한 Core 정상 390건 중 14건(3.59%)을 공격으로 판정했다.

### [Integrated Gradients](reports/integrated_gradients.md)

참조 근거를 평가할 수 있는 **1,329개 입력–유형 쌍**에서 토큰 순위의 Macro AP는 IG **0.4654**, 무작위 **0.3040**으로 차이는 **+0.1614**였다. 30% 마스킹 요청 시 유형별 평균 logit 감소량의 Macro 평균은 IG 2.247, 참조 근거 1.778, 무작위 0.800이었다.

## 실행 환경과 순서

기록된 환경은 Windows x64, Python 3.12.10, PyTorch 2.10.0+cu126, Transformers 5.22.1, Captum 0.9.0이다. Python 3.12가 `python`으로 실행되는 PowerShell에서 저장소 루트를 기준으로 설치한다.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install torch==2.10.0+cu126 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -m src.torch_check
```

[실행 가이드](RUN_GUIDE.md)에 CPU 설치법과 단계별 명령, 입력·출력, 해시 검증 방법을 정리했다. 기존 결과를 보존하려면 새 복제본에서 실행한다.

1. 환경 설치 후 Hugging Face에서 Core를 `datasets`로 저장하고, GitHub에서 PIAtlas 원본을 받는다. Hugging Face의 DistilBERT와 MiniLM을 지정 리비전으로 `artifacts/shared/models/`에 받는다.
2. PIAtlas를 전처리하고 MiniLM으로 중복 후보를 생성한다. 고정 규칙을 적용한 뒤 저장소의 manifest와 대조한다.
3. `src.reproduce_stage1` → `src.stage2` → `src.stage2_tfidf_lr` 순서로 학습·평가한다. 두 DistilBERT 체크포인트는 각 학습 단계에서 생성된다.
4. Binary IG → 수치 검증 및 유형별 IG·Evidence Alignment → Token Masking → 교차 중복 검사 및 End-to-End → 독립 검산과 대표 히트맵 생성을 진행한다.

## 실험 산출물

원문이 든 `data/raw/`와 모델·실행 기록이 든 `artifacts/`는 Git에서 제외한다. 아래 파일은 해당 실험을 실행한 뒤 로컬에서 확인할 수 있다.

| 경로 | 주요 파일 |
|---|---|
| `data/raw/piatlas/final/` | `curated.jsonl`, `split_manifest.jsonl`, `statistics.json` |
| `artifacts/stage1/core-reproduction/` | `distilbert/`, `core_csv/`, `thresholds.json`, `metrics.json`, 분할별 예측 |
| `artifacts/stage2/classifier/`, `artifacts/stage2/tfidf-lr/` | `checkpoint/` 또는 `model.joblib`, 임계값, 지표, 예측 |
| `artifacts/ig/` | 이진 기여도, 수치 검증, 유형별 근거 정렬, 마스킹 결과와 곡선 |
| `artifacts/overall/` | `cross-dataset-overlap/review.json`, `end-to-end/summary.json`, `final-review/verification.json` 및 대표 히트맵 |
