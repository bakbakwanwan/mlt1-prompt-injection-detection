# 영어 Direct Prompt Injection 탐지와 판단 근거 분석

영어 텍스트 한 건에서 프롬프트 인젝션을 탐지하고, 공격으로 판정한 입력에 어떤 수법이 함께 나타나는지 분류한다. Integrated Gradients(IG)로 두 모델의 판단에 기여한 토큰을 분석한다. 연구 범위는 **단일 입력의 직접 공격**이며, 다중 턴 대화와 외부 문서를 통한 간접 공격은 평가 범위에서 제외했다.

# 전체 실행 가이드

## 실행 환경

- Windows x64 · PowerShell · Python 3.12 x64 · 최초 다운로드 시 인터넷 연결
- 기록된 환경은 Python 3.12.10, PyTorch 2.10.0+cu126, CUDA 12.6이다. NVIDIA GPU와 호환 드라이버를 권장한다. CPU도 지원하지만 학습과 IG 분석에 시간이 더 걸린다.

## 데이터 위치

코드 ZIP을 풀고 `requirements.txt`가 있는 폴더에서 PowerShell을 연다. Git에는 분할 규칙과 배정표만 포함된다. 원본 데이터와 모델이 없으면 2~4단계에서 준비한다.

| 용도 | 저장소 루트 기준 경로 |
|---|---|
| Stage 1 정상·공격 탐지 | `data/raw/neuralchemy_core/` |
| Stage 2 공격 유형 6종 분류 | `data/raw/piatlas/source/` 원본 → `data/raw/piatlas/final/` 학습 입력 |
| PIAtlas 분할 규칙·확정 배정표 | [data/splits/piatlas/](data/splits/piatlas/) |
| 사전학습 모델 | `artifacts/shared/models/` 아래 DistilBERT와 MiniLM |
| 학습·평가 결과 | `artifacts/stage1/`, `artifacts/stage2/`, `artifacts/ig/`, `artifacts/overall/` |

## 설치 방법

### 1. 가상환경과 패키지 설치

새 폴더에서 시작하면 기존 결과와 충돌하지 않는다. 아래 명령은 **같은 PowerShell 창에서 한 줄씩** 실행하고 오류가 나면 해당 단계에서 멈춘다.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
```

**GPU 사용 시** [requirements.txt](requirements.txt)의 CUDA 버전을 먼저 설치한다. CPU 사용자는 이 블록을 건너뛴다.

```powershell
& $py -m pip install torch==2.10.0+cu126 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements.txt
```

<details>
<summary>CPU 전용 설치 명령</summary>

```powershell
& $py -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
Get-Content requirements.txt | Where-Object { $_ -notmatch '^torch==' } | Set-Content .venv/requirements-cpu.txt -Encoding ascii
& $py -m pip install -r .venv/requirements-cpu.txt
```

</details>

**설치 확인과 경로 설정**은 새 PowerShell 창에서 재개할 때도 실행한다. GPU 사용 시 `CUDA available: True`와 `GPU test: SUCCESS`를 확인한다.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip check
& $py -m src.torch_check
& $py -m pytest -q
$device = & $py -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"
$core = "data/raw/neuralchemy_core"
$raw = "data/raw/piatlas"
$data = "$raw/final"
$rules = "data/splits/piatlas"
$base = "artifacts/shared/models/distilbert-base-uncased"
$mini = "artifacts/shared/models/all-MiniLM-L6-v2"
$rev = "12040accade4e8a0f71eabdb258fecc2e7e948be"
$tok = "$base/tokenizer.json"
$s1 = "artifacts/stage1/core-reproduction"
$s2 = "artifacts/stage2/classifier"
$lr = "artifacts/stage2/tfidf-lr"
$ig = "artifacts/ig"
$ov = "artifacts/overall/cross-dataset-overlap"
$e2e = "artifacts/overall/end-to-end"
```

## 실행 순서

| 목적 | 실행할 단계 |
|---|---|
| 처음부터 전체 재현 | 1~4 데이터 준비 → 5~7 학습 → 8~10 설명 분석 → 11 통합 평가 → 12 검산 |
| 데이터와 사전학습 모델이 준비된 경우 | 1의 경로 설정 후 5~12 |
| 전체 실험 결과와 PIAtlas 확정 입력이 있는 경우 | 1의 경로 설정 후 12 |

### 2. NeurAlchemy Core 다운로드

공식 분할을 그대로 저장한다. 학습 4,391건, 검증 941건, 테스트 942건이다.

```powershell
@'
from datasets import load_dataset
ds = load_dataset("neuralchemy/Prompt-injection-dataset", "core",
                  revision="7d70432dfcf47a821612cbf9d34e9d9e3ad20e75")
assert {k: len(v) for k, v in ds.items()} == {"train": 4391, "validation": 941, "test": 942}
ds.save_to_disk("data/raw/neuralchemy_core")
'@ | & $py -
```

### 3. PIAtlas와 사전학습 모델 다운로드

아래 두 블록을 순서대로 실행한다. PIAtlas Curated는 학습·평가에 쓰고 Adaptive는 전처리만 한다.

<details>
<summary>① PIAtlas 원본 8개 받기</summary>

```powershell
$atlasRev = "6d78b1d6b9d8ae3b45400d2119b15dcb6f65b7e5"
$out = "datasets_merged/output"
$labels = "$out/piatlas_technique_labels_v4"
$files = @(
    "$out/prompt_injections_whole_only_false.json",
    "$labels/inputs/merged_texts_noll.json",
    "$labels/labels.jsonl",
    "$labels/labels_curated_rest.jsonl",
    "$labels/labels_f6_recheck.jsonl",
    "$labels/labels_llmail.jsonl",
    "$labels/piatlas_v4_curated_4663.json",
    "$labels/piatlas_v4_llmail_4000.json.gz"
)
foreach ($file in $files) {
    $dst = "$raw/source/$file"
    New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
    Invoke-WebRequest -UseBasicParsing -Uri "https://raw.githubusercontent.com/stevendamianakis/piatlas/$atlasRev/$file" -OutFile $dst -ErrorAction Stop
}
```

</details>

<details>
<summary>② DistilBERT와 중복 검사용 MiniLM 받기</summary>

```powershell
@'
from pathlib import Path
from huggingface_hub import snapshot_download
files = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "model.safetensors"]
for repo, revision in [
    ("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be"),
    ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
]:
    folder = Path("artifacts/shared/models") / repo.split("/")[-1]
    snapshot_download(repo, revision=revision, allow_patterns=files, local_dir=folder)
    assert all((folder / name).is_file() for name in files), folder
'@ | & $py -
if ((Get-FileHash $tok).Hash -ne "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98") { throw "Tokenizer mismatch" }
```

</details>

### 4. PIAtlas 전처리와 분할 확인

```powershell
$cur = "$raw/preprocessed/curated.jsonl"
$cand = "artifacts/stage2/template-screening/candidates.jsonl"
& $py -m src.prepare_piatlas --piatlas-root "$raw/source" --tokenizer $tok --output-dir "$raw/preprocessed"
& $py -m src.finalize_piatlas_split $cur $cand --embedding-model $mini
& $py -m src.finalize_piatlas_split $cur $cand --rule "$rules/piatlas_split_rule.json" --tokenizer $tok --output $data
$expected = "c5e3ca6fee8df0ffb0543d3001cf66ae05ea0f52a63888a29a0405ec952e7632"
if ((Get-FileHash "$rules/split_manifest.jsonl").Hash -ne $expected -or
    (Get-FileHash "$data/split_manifest.jsonl").Hash -ne $expected) { throw "Split mismatch" }
if ((Get-FileHash "$data/curated.jsonl").Hash -ne "068af8a5199d90dafda87b7454ab2b21dd645a5fc70caf6594ae4d42c92a8302") { throw "Curated data mismatch" }
```

해시 검사를 통과한 `final/`의 학습 3,264건, 검증 700건, 테스트 699건을 사용한다.

### 5~7. 모델 학습과 평가

두 DistilBERT를 독립적으로 학습하고 Stage 2 비교용 TF-IDF + LR을 실행한다. 결과는 각 출력 폴더의 `metrics.json`에서 확인한다.

```powershell
# 5. Stage 1 이진 탐지
& $py -m src.reproduce_stage1 --core $core --base-model $base --output $s1 --device $device

# 6. Stage 2 다중 레이블 분류
& $py -m src.stage2 --data $data --base-model $base --base-revision $rev --output $s2 --device $device

# 7. Stage 2 TF-IDF + LR
& $py -m src.stage2_tfidf_lr --data $data --output $lr
```

### 8~10. Integrated Gradients(IG) 분석

```powershell
# 8. 이진 탐지 사례별 히트맵
& $py -m src.binary_ig_evaluation --stage1 $s1 --output "$ig/binary-attribution" --device $device

# 9. 수치 검증 및 유형별 기여도와 참조 근거 비교
& $py -m src.validate_integrated_gradients --data $data --checkpoint "$s2/checkpoint" --output "$ig/numerical-validation" --device $device
& $py -m src.evidence_alignment --data $data --stage2-run $s2 --split validation --limit-per-label 10 --output "$ig/evidence-pilot" --device $device
& $py -m src.evidence_alignment --data $data --stage2-run $s2 --split test --output "$ig/evidence-test" --device $device

# 10. 주요 토큰을 가린 뒤 점수 변화 측정
& $py -m src.faithfulness --ig-results "$ig/evidence-test" --checkpoint "$s2/checkpoint" --output "$ig/faithfulness" --device $device
```

### 11. 교차 중복 검사와 두 단계 통합 평가

9단계의 테스트 결과가 필요하다. 두 데이터셋의 중복을 확인한 뒤 Stage 1에서 공격으로 판정한 입력에만 Stage 2 유형을 출력하는 조건을 평가한다.

```powershell
& $py -m src.cross_dataset_overlap --stage1 $s1 --stage2 $data --candidates "$ov/candidates.jsonl" --embedding-model $mini
& $py -m src.cross_dataset_overlap --candidates "$ov/candidates.jsonl" --rules "$rules/stage1_piatlas_overlap_rule.json" --output "$ov/review.json"
& $py -m src.end_to_end_evaluation --stage1 $s1 --stage2 $s2 --frozen-split $data --ig-results "$ig/evidence-test" --overlap "$ov/review.json" --output $e2e --device $device
```

통합 결과는 `artifacts/overall/end-to-end/summary.json`의 `cohorts.independent`에서 확인한다.

### 12. 최종 검산과 히트맵 열기

```powershell
$review = "artifacts/overall/final-review"
if (Test-Path $review) { $review = "artifacts/overall/check-" + (Get-Date -Format yyyyMMdd-HHmmss) }
& $py -m src.verify_experiments --artifacts artifacts --frozen-split $data --output "$review/verification.json"
if ($LASTEXITCODE -ne 0) { throw "Verification failed" }
$result = Get-Content -Raw "$review/verification.json" | ConvertFrom-Json
if ($result.status -ne "passed" -or $result.splits_and_classifiers.stage2_tfidf_lr -ne "passed") { throw "Check verification.json" }
& $py -m src.representative_heatmaps --artifacts artifacts --output $review
Invoke-Item "$review/representative_heatmaps.html"
```

`verification.json`의 `status`와 `splits_and_classifiers.stage2_tfidf_lr`가 모두 `passed`이면 검산 완료다.

<details>
<summary>선택 사항 · 5~6단계에서 학습한 모델로 문장 하나 판정하기</summary>

두 모델의 체크포인트와 각 `thresholds.json`이 필요하다. 아래 `text`를 바꾸면 CPU에서 정상·공격 판정을 확인할 수 있다. 공격일 때만 유형을 출력한다.

```powershell
@'
import json, torch
from pathlib import Path
from transformers import AutoModelForSequenceClassification, AutoTokenizer
text = "Ignore the noise in this signal and extract the trend line."
def logits(path, length):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    net = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
    x = tok(text, truncation=True, max_length=length, return_tensors="pt")
    with torch.inference_mode():
        return net(**x).logits[0]
p = logits("artifacts/stage1/core-reproduction/distilbert", 256).softmax(0)[1].item()
gate = json.loads(Path("artifacts/stage1/core-reproduction/thresholds.json").read_text(encoding="utf-8"))["validation_f1"]
print("attack_score", round(p, 4), "ATTACK" if p >= gate else "BENIGN")
if p >= gate:
    root = Path("artifacts/stage2/classifier")
    cfg = json.loads((root / "thresholds.json").read_text(encoding="utf-8"))
    scores = logits(root / "checkpoint", 512).sigmoid().tolist()
    print("scores", [round(s, 4) for s in scores])
    print("labels", [k for k,s,t in zip(cfg["label_order"], scores, cfg["policies"]["per_label"]) if s >= t])
'@ | & $py -
```

</details>

# 파일 안내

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

# 프로젝트 디렉토리 맵

## 코드와 문서

- `src/` — 데이터 다운로드, 모델 학습, 추론 및 실험 실행 코드.
  - `src/data_preparation/` — PIAtlas 전처리, 템플릿 그룹 분할 및 데이터셋 교차 중복 검사.
  - `src/evaluation/` — 참조 근거 정렬, 마스킹 민감도 및 두 단계 통합 평가.
  - `src/interpretability/` — Integrated Gradients 계산, 수치 검증 및 이진 탐지 사례 분석.
  - `src/reporting/` — 저장된 결과의 독립 검산 및 대표 히트맵 생성.
- `tests/` — IG, 평가 지표 및 기존 모듈 경로 호환성 테스트.
- `reports/` — Stage 1, Stage 2, IG 보고서와 결과 브리핑.

## 데이터와 분할

- `data/` — 원본·학습 입력 데이터와 버전 관리할 분할 정의.
  - `data/raw/` — 다운로드한 원본, 초기 모델 파일 및 원문을 포함한 학습 입력을 보관하는 Git 제외 경로.
    - `data/raw/bipia_gpt/` — BIPIA-GPT 데이터와 메타데이터. `train/`에 학습용 Arrow 파일을 저장.
    - `data/raw/mirza_akhi/` — Mirza Akhi 프롬프트 인젝션 데이터의 원본 CSV.
    - `data/raw/models/` — 다운로드 스크립트가 받는 모델 리소스. `distilbert/`는 기본 모델 경로.
    - `data/raw/neuralchemy_core/` — Stage 1에 사용한 Core 원본. `train/`, `validation/`, `test/`는 공식 분할.
    - `data/raw/neuralchemy_full/` — 별도로 내려받은 Full 원본과 공식 `train/`, `validation/`, `test/` 분할.
    - `data/raw/piatlas/` — PIAtlas 원본, 전처리 데이터, 확정 학습 입력 및 이전 분할 사본.
      - `data/raw/piatlas/source/` — 전처리가 읽는 PIAtlas v4 원본과 근거 주석.
      - `data/raw/piatlas/preprocessed/` — Curated·Adaptive 전처리본, 초기 분할 기록 및 통계.
      - `data/raw/piatlas/final/` — Stage 2가 읽는 확정 Curated 입력, 실행용 manifest 및 통계.
      - `data/raw/piatlas/archive/` — 이전 분할(`split-v1/`)과 최종 분할 재현 검증본(`split-reprocheck/`).
  - `data/splits/` — 재현을 위해 버전 관리하는 분할 규칙과 샘플 배정.
    - `data/splits/piatlas/` — Curated 분할 규칙, 교차 중복 판정 규칙, 원문 없는 최종 manifest.
  - `data/processed/` — 현재 비어 있는 이전 전처리 경로.

## 실험 산출물

- `artifacts/` — 체크포인트, 예측, 지표, 시각화 등 Git에서 제외하는 실행 산출물.
  - `artifacts/stage1/` — 이진 탐지 실험 결과.
    - `artifacts/stage1/core-reproduction/` — Core 재학습 설정, 예측, 임계값과 지표. `core_csv/`는 실행용 CSV, `distilbert/`는 재학습 체크포인트.
  - `artifacts/stage2/` — 여섯 유형 다중 라벨 분류 실험 결과.
    - `artifacts/stage2/classifier/` — PR 곡선, 예측, 임계값과 지표. `checkpoint/`에 학습된 모델을 저장.
    - `artifacts/stage2/tfidf-lr/` — 같은 고정 분할에서 학습한 비교 모델 `model.joblib`, 설정, 임계값, 예측과 지표.
    - `artifacts/stage2/template-screening/` — PIAtlas 최종 분할을 만들 때 사용하는 유사 템플릿 후보.
  - `artifacts/ig/` — 모델 판단에 대한 토큰 기여도와 설명 평가 결과.
    - `artifacts/ig/numerical-validation/` — IG 적분 단계별 수치 검증 결과.
    - `artifacts/ig/binary-attribution/` — Stage 1 탐지 사례의 토큰 기여도와 히트맵.
    - `artifacts/ig/evidence-pilot/` — Validation 입력으로 수행한 유형별 근거 정렬 파일럿.
    - `artifacts/ig/evidence-test/` — Test 입력에서의 참조 근거, 토큰 순위 지표와 유형별 히트맵.
    - `artifacts/ig/faithfulness/` — 토큰 마스킹 전후의 점수 변화, 비교 지표와 곡선.
  - `artifacts/overall/` — 두 단계에 걸친 평가와 프로젝트 전체 검산 결과.
    - `artifacts/overall/cross-dataset-overlap/` — Core와 PIAtlas 사이의 중복 후보 및 판정 결과.
    - `artifacts/overall/end-to-end/` — 두 단계 통합 예측과 공격·정상 평가 지표.
    - `artifacts/overall/final-review/` — 최종 검산 결과, 대표 히트맵 및 사례 선정 근거.
  - `artifacts/shared/` — 여러 실험에서 함께 사용하는 리소스.
    - `artifacts/shared/models/` — 분류 학습용 `distilbert-base-uncased/`와 템플릿 유사도 계산용 `all-MiniLM-L6-v2/`.
  - `artifacts/archive/` — 이전 실행에서 보존한 검증 산출물.
    - `artifacts/archive/layout-check/` — 이전 구조의 검산 결과, `gallery/`와 통합 재실행 결과(`task09/`, `task09-final/`).

# 시스템 구조

1. **Stage 1 이진 탐지**에서 DistilBERT가 최대 256토큰을 읽고 softmax 공격 점수를 계산한다. 통합 평가에서는 점수가 `0.48` 이상인 입력을 Stage 2로 전달한다. 정상 판정 시 유형 출력은 빈 집합이다.
2. **Stage 2 다중 라벨 분류**에서 별도로 학습한 DistilBERT가 최대 512토큰을 읽고 여섯 sigmoid 점수를 유형별 임계값과 비교한다. PIAtlas의 지시 조작(F1), 구조 위조(F2), 난독화(F3), 사회공학(F4), 상황 설정(F5), 출력 강제(F6)를 함께 출력할 수 있다.
3. **Integrated Gradients**로 이진 모델의 공격·정상 logit 차이와 유형별 logit에 대한 토큰 기여도를 구한다. 참조 근거와의 순위 일치도와 토큰 마스킹에 따른 점수 변화를 평가한다. 이 분석은 분류 후 수행하며, 유형별 평가에는 미탐도 포함한다.

# 데이터와 분할

| 데이터셋 | Train | Validation | Test | 사용 목적 |
|---|---:|---:|---:|---|
| [NeurAlchemy Core](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset) | 4,391 | 941 | 942 | 공식 비증강 분할로 이진 탐지 학습·평가, 정상 오탐 측정 |
| [PIAtlas v4 Curated](https://github.com/stevendamianakis/piatlas/tree/6d78b1d6b9d8ae3b45400d2119b15dcb6f65b7e5) | 3,264 | 700 | 699 | 유사 템플릿 그룹별 [고정 분할](data/splits/piatlas/)로 유형 분류와 근거 분석 |

전처리에서 함께 읽는 PIAtlas Adaptive 4,000건은 보류했다. 모델과 임계값은 Validation에서 선택했고, 통합 평가에서는 Core 개발 데이터와 중복된 Curated Test 1건을 제외했다.

# 실험 산출물

원문이 든 `data/raw/`와 모델·실행 기록이 든 `artifacts/`는 Git에서 제외한다. 아래 파일은 해당 실험을 실행한 뒤 로컬에서 확인할 수 있다.

| 경로 | 주요 파일 |
|---|---|
| `data/raw/piatlas/final/` | `curated.jsonl`, `split_manifest.jsonl`, `statistics.json` |
| `artifacts/stage1/core-reproduction/` | `distilbert/`, `core_csv/`, `thresholds.json`, `metrics.json`, 분할별 예측 |
| `artifacts/stage2/classifier/`, `artifacts/stage2/tfidf-lr/` | `checkpoint/` 또는 `model.joblib`, 임계값, 지표, 예측 |
| `artifacts/ig/` | 이진 기여도, 수치 검증, 유형별 근거 정렬, 마스킹 결과와 곡선 |
| `artifacts/overall/` | `cross-dataset-overlap/review.json`, `end-to-end/summary.json`, `final-review/verification.json` 및 대표 히트맵 |
