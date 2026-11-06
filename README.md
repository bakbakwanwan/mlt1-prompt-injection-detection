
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


## 구조

추후 구체화 되면 작성 예정