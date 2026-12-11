
## 초기 레포 설정
### 1. 가상환경 및 패키지
python version : 3.11.9
해당 버전 python 설치 후 아래 명령어 실행

```bash
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

이후 src/torch_check.py 실행하여 아래처럼 나오면 설치 완료
```
PyTorch: 2.10.0+cu126
Transformers: 5.22.1
PyTorch CUDA: 12.6
CUDA available: True
GPU: **해당하는 GPU**
GPU capability: **해당 GPU 사양 따라**
GPU computation: cuda: ** 이것도 아마 GPU 사양 따라? **
GPU test: SUCCESS
```
CUDA available이 True, GPU Test가 SUCCESS인 것만 확인하면 됩니다.

### 2. 모델 및 데이터셋 설치
Hugging face Auth 먼저 해결해주세요
```
hf auth login
```
브라우저 방식이 낫습니다. .env는 .gitignore에 포함하긴 했는데 그렇다고 같이 두면 코덱스 같은거 돌릴 때 좀 애매하긴 해요

로그인 후에 src/download_resources.py 실행해주심 됩니다. BIPIA-GPT는 무조건 로그인해야 설치되니까 참고하세용.


## 이진 탐지 파이프라인

가공이 끝난 UTF-8 CSV를 학습, 검증, 테스트 파일로 받습니다. 각 파일은 `text`, `label` 컬럼과 두 클래스의 샘플을 포함해야 합니다. 라벨은 `BENIGN` / `ATTACK` 또는 `0` / `1`입니다. 데이터 담당자가 정한 분할을 그대로 사용합니다.

```powershell
python -m src.pipeline train --train data/raw/binary/train.csv --validation data/raw/binary/validation.csv --test data/raw/binary/test.csv
python -m src.pipeline predict --text "Summarize the meeting notes." --explanation-html artifacts/binary/explanation.html
```

두 모델은 같은 학습 파일로 학습하고 같은 검증·테스트 파일로 각각 평가합니다. DistilBERT는 검증 F1이 가장 높은 체크포인트를 저장합니다. 두 모델의 Precision, Recall, F1은 `artifacts/binary/metrics.json`에 저장하고, 예측은 모델별 공격 점수와 판정을 JSON으로 출력합니다. 판정 기준은 공격 점수 0.5입니다.

`--explanation-html`은 DistilBERT의 Integrated Gradients 결과를 HTML로 저장합니다. 주황색 토큰은 공격 쪽으로, 파란색 토큰은 정상 쪽으로 점수를 움직인 기여를 표시합니다. JSON에 토큰별 기여도만 넣으려면 `--explain`을 사용합니다.

CUDA가 있으면 자동으로 사용합니다. CPU에서는 `--device cpu`를 지정할 수 있습니다. 새 실험을 실행할 때는 `--run-dir artifacts/실험명`으로 새 경로를 지정하고, 예측할 때 같은 경로를 넘깁니다.

## 연구 코드 구조

디렉토리별 역할은 [DIRECTORY_MAP.md](DIRECTORY_MAP.md), Python 파일별 역할은 [CODE_MAP.md](CODE_MAP.md)를 참고하세요.

| 위치 | 역할 |
|---|---|
| `src/data_preparation/` | PIAtlas 전처리, 분할 고정, Core–PIAtlas 교차 중복 검사 |
| `src/pipeline.py`, `src/reproduce_stage1.py`, `src/stage2.py` | 기존 Stage 1, Core 재현, Stage 2 학습·분류 평가 |
| `src/interpretability/` | 공통 IG, 수치 검증, Binary IG 사례 분석 |
| `src/evaluation/` | Evidence Alignment, Faithfulness, End-to-End 평가 |
| `src/reporting/` | 저장 결과 독립 검산과 대표 Heatmap 생성 |

연구 코드는 역할별 하위 폴더에 있습니다. `python -m src.<모듈명>` 명령과 기존 import는 호환 진입점으로 사용할 수 있습니다. 원본과 원문을 포함한 PIAtlas 전처리·학습 입력은 `data/raw/`에 있습니다. PIAtlas 분할 규칙과 확정된 샘플 배정은 [data/splits/piatlas/](data/splits/piatlas/), 실험 산출물은 `artifacts/`에 있습니다.

실험 산출물은 `artifacts/stage1/`(이진 탐지), `artifacts/stage2/`(유형 분류), `artifacts/ig/`(기여도 분석), `artifacts/overall/`(통합 평가와 최종 검산)로 나뉩니다. 공통 사전학습 모델은 `artifacts/shared/models/`에, 이전 검증 결과는 `artifacts/archive/`에 있습니다. 이전 PIAtlas 분할의 원문 포함 사본은 `data/raw/piatlas/archive/`에 보관합니다.

### Stage 2 TF-IDF + LR 베이스라인

6개 공격 유형별 One-vs-Rest Logistic Regression을 같은 고정 분할로 학습하고, DistilBERT와 동일한 Validation 임계값 정책 및 평가 지표를 저장합니다.

```powershell
.\.venv\Scripts\python.exe -m src.stage2_tfidf_lr --data data/raw/piatlas/final --output artifacts/stage2/tfidf-lr
```

모델은 `model.joblib`, 설정은 `run_config.json`, 비교 지표는 `metrics.json`, 샘플별 점수와 판정은 `validation_predictions.jsonl` 및 `test_predictions.jsonl`에 저장됩니다.

## 최종 보고서

- [결과 브리핑](reports/results_briefing.md)
- [Stage 1 · 이진 탐지](reports/stage1_binary_detection.md)
- [Stage 2 · 공격 유형 분류와 통합 평가](reports/stage2_attack_classification.md)
- [IG · 판단 근거 분석](reports/integrated_gradients.md)
