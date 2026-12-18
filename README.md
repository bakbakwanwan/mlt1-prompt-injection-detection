# 영어 Direct Prompt Injection 탐지와 판단 근거 분석

영어 텍스트 한 건에서 프롬프트 인젝션을 탐지하고, 공격으로 판정한 입력에 어떤 수법이 함께 나타나는지 분류한다. Integrated Gradients(IG)로 두 모델의 판단에 기여한 토큰을 분석한다. 연구 범위는 **단일 입력의 직접 공격**이며, 다중 턴 대화와 외부 문서를 통한 간접 공격은 평가 범위에서 제외했다.

[결과 브리핑](reports/results_briefing.md) · [코드 구성](CODE_MAP.md) · [디렉토리 구성](DIRECTORY_MAP.md)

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

`verification.json`의 `status`와 `splits_and_classifiers.stage2_tfidf_lr`가 모두 `passed`이면 검산 완료다. 실험 수치와 해석은 [결과 브리핑](reports/results_briefing.md)을 참고한다. 재학습 시에는 해당 실행의 모델과 임계값을 함께 사용한다.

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
