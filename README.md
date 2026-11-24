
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
python -m src.pipeline train --train data/processed/train.csv --validation data/processed/validation.csv --test data/processed/test.csv
python -m src.pipeline predict --text "Summarize the meeting notes." --explanation-html artifacts/binary/explanation.html
```

두 모델은 같은 학습 파일로 학습하고 같은 검증·테스트 파일로 각각 평가합니다. DistilBERT는 검증 F1이 가장 높은 체크포인트를 저장합니다. 두 모델의 Precision, Recall, F1은 `artifacts/binary/metrics.json`에 저장하고, 예측은 모델별 공격 점수와 판정을 JSON으로 출력합니다. 판정 기준은 공격 점수 0.5입니다.

`--explanation-html`은 DistilBERT의 Integrated Gradients 결과를 HTML로 저장합니다. 주황색 토큰은 공격 쪽으로, 파란색 토큰은 정상 쪽으로 점수를 움직인 기여를 표시합니다. JSON에 토큰별 기여도만 넣으려면 `--explain`을 사용합니다.

CUDA가 있으면 자동으로 사용합니다. CPU에서는 `--device cpu`를 지정할 수 있습니다. 새 실험을 실행할 때는 `--run-dir artifacts/실험명`으로 새 경로를 지정하고, 예측할 때 같은 경로를 넘깁니다.
