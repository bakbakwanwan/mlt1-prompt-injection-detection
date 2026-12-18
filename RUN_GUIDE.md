# 전체 실험 실행 가이드

Windows PowerShell에서 저장소 루트를 작업 폴더로 삼고 같은 창에서 1~12단계를 실행한다. 각 단계가 성공한 뒤 다음 단계로 넘어간다. 기존 실험 자료가 있다면 새 폴더에 복제한다. 일부 명령은 새 출력 폴더나 새 후보 파일을 요구하며, 다른 명령은 같은 이름의 결과를 덮어쓴다.

- **처음 실행**할 때는 Git, Python 3.12 x64, 인터넷 연결이 필요하다. `data/raw/`와 `artifacts/`는 Git에 포함되지 않는다. 분할 규칙 두 개와 확정 배정표는 [data/splits/piatlas/](data/splits/piatlas/)에 있다.
- **전체 산출물이 있는 경우**에는 1단계의 환경 확인과 경로 설정 후 12단계만 실행할 수 있다. 두 학습 체크포인트와 각 `thresholds.json`이 있다면 마지막 단건 추론 예제도 실행할 수 있다.
- 아래 수치는 **저장된 실행의 대조값**이다. seed는 42다. 장치나 연산 환경이 달라지면 학습 결과와 Validation에서 선택한 임계값이 달라질 수 있다. 재학습한 모델의 임계값과 후속 예측은 같은 실행에서 가져온다.

## 1. Python 환경과 의존성 설치

기록된 환경은 Windows x64, Python 3.12.10, RTX 3050 Laptop GPU, PyTorch 2.10.0+cu126, CUDA 런타임 12.6, Transformers 5.22.1, Captum 0.9.0이다. GPU를 사용하려면 호환 NVIDIA 드라이버가 필요하다.

### 새 복제본과 가상환경

이미 제출본이 있다면 복제와 폴더 이동은 생략한다. `python --version`이 3.12인지 확인한다. 여러 버전이 설치된 경우 Python 3.12 실행 파일의 전체 경로를 사용해 가상환경을 만든다.

```powershell
git clone --branch stage2-tfidflr https://github.com/bakbakwanwan/mlt1-prompt-injection-detection.git
Set-Location mlt1-prompt-injection-detection
git rev-parse HEAD
python --version
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
```

### GPU 또는 CPU 중 하나 선택

GPU 환경에서는 [requirements.txt](requirements.txt)에 고정한 CUDA 빌드를 먼저 설치한다.

```powershell
& $py -m pip install torch==2.10.0+cu126 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements.txt
```

CPU 환경에서는 CUDA 빌드 한 줄만 뺀 사본을 가상환경에 만든다. CPU에서 전체 학습과 IG 계산은 오래 걸릴 수 있다.

```powershell
& $py -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
Get-Content requirements.txt | Where-Object { $_ -notmatch '^torch==' } | Set-Content .venv/requirements-cpu.txt -Encoding ascii
& $py -m pip install -r .venv/requirements-cpu.txt
```

### 환경 확인과 공통 경로

새 PowerShell 창에서 재개할 때도 아래 블록을 먼저 실행한다. GPU 환경에서는 `CUDA available: True`와 `GPU test: SUCCESS`를 확인한다. CPU에서는 `False`가 정상이다.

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

## 2. NeurAlchemy Core 확보

[Core 원본](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset/tree/7d70432dfcf47a821612cbf9d34e9d9e3ad20e75/core)을 `datasets`로 받아 공식 분할을 유지한다. 학습 당시 Core 리비전 기록은 없지만, 아래 리비전에서 다시 받은 세 분할의 Arrow와 변환 CSV 해시가 기존 `dataset.json`과 일치했다.

```powershell
@'
from datasets import load_dataset
ds = load_dataset("neuralchemy/Prompt-injection-dataset", "core",
                  revision="7d70432dfcf47a821612cbf9d34e9d9e3ad20e75")
assert {k: len(v) for k, v in ds.items()} == {"train": 4391, "validation": 941, "test": 942}
ds.save_to_disk("data/raw/neuralchemy_core")
'@ | & $py -
```

`$core/dataset_dict.json`과 `train/`, `validation/`, `test/` 아래의 Arrow, `state.json`, `dataset_info.json`이 필요하다. Windows에서 캐시 경로가 길어 `WinError 206`이 발생하면 `$env:HF_DATASETS_CACHE = "$HOME/hf_ds"`로 짧게 설정하고 다시 실행한다.

## 3. PIAtlas 원본과 사전학습 모델 확보

### PIAtlas v4

[고정 리비전](https://github.com/stevendamianakis/piatlas/tree/6d78b1d6b9d8ae3b45400d2119b15dcb6f65b7e5/datasets_merged/output)에서 전처리가 읽는 파일 8개를 원래 디렉토리 구조로 받는다. Curated와 Adaptive 원본, 원문 대조용 두 파일, 최초 주석과 추가·재검토 주석을 포함한다. Adaptive는 전처리만 하고 학습·평가에서 제외한다. 압축 파일은 그대로 둔다.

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

### DistilBERT와 MiniLM

두 분류기의 초기 가중치와 전처리 토크나이저는 [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be)를 사용한다. 유사 템플릿과 교차 중복 후보 생성에는 [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)을 사용한다. 1단계의 `$base`, `$mini`에 각각 5개 파일을 저장한다.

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

공개 리소스의 요청 제한이 걸리면 `.\.venv\Scripts\hf.exe auth login`으로 로그인한 뒤 다시 받는다. 이후 학습과 평가 코드는 로컬 파일을 사용한다.

## 4. PIAtlas 전처리와 고정 분할 복원

3단계의 `source/`와 `$tok`로 원문·근거를 연결한다. `preprocessed/`의 배정은 임시다. 다음으로 `$mini`로 후보 목록을 **생성**하고, Git에 있는 `piatlas_split_rule.json`과 토크나이저로 최종 배정을 계산한다. 확정 manifest는 결과 대조에 사용한다.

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

- `preprocessed/`에는 `curated.jsonl`, `adaptive.jsonl`, 임시 manifest와 통계가 생긴다. 제출 전 재검증에서 기존 초안과 960건의 `split`만 달랐다. 확정 단계가 임시 배정을 다시 계산하므로 최종 입력과 배정표는 저장본과 바이트 단위로 일치했다.
- `$data`에는 `curated.jsonl`, `split_manifest.jsonl`, `statistics.json`이 있어야 한다. Train/Validation/Test는 3,264/700/699건이고 그룹 교집합은 모두 0이다.
- 검사에 실패하면 학습 전에 원본 리비전, 토크나이저, 후보 생성에 쓴 모델, manifest 줄바꿈(LF)을 확인한다. 저장본의 `$cand`에는 후보 16,651쌍이 있다. 11단계의 교차 중복 후보는 별도 파일이다.

## 5. Stage 1 학습 및 평가

2단계의 Core와 3단계의 DistilBERT를 사용한다. 공식 라벨 수, 비증강 여부, 그룹 및 정규화 텍스트의 분할 간 중복을 점검한 뒤 CSV로 변환하고 이진 모델을 학습한다.

```powershell
& $py -m src.reproduce_stage1 --core $core --base-model $base --output $s1 --device $device
```

`$s1`에 `core_csv/`, `dataset.json`, `run_config.json`, `distilbert/`, `legacy_metrics.json`, `thresholds.json`, `metrics.json`, `validation_predictions.jsonl`, `test_predictions.jsonl`이 생긴다. 단독 비교는 `test.fixed_0.5`(F1 96.34%), 보조 결과는 `test.validation_f1`(임계값 0.48, F1 96.53%)이다. 중간 발표의 TF-IDF + LR, ProtectAI v2 및 당시 DistilBERT 수치는 이 실행으로 재생성되지 않는다.

## 6. Stage 2 학습 및 평가

4단계의 확정 입력 세 파일과 3단계의 사전학습 모델을 사용한다. Stage 1과 독립적으로 여섯 유형을 학습한다. `--base-revision`은 로컬에 다운로드한 모델의 리비전을 기록한다.

```powershell
& $py -m src.stage2 --data $data --base-model $base --base-revision $rev --output $s2 --device $device
```

`$s2`에 `checkpoint/`, `run_config.json`, `thresholds.json`, `metrics.json`, Validation·Test 예측 JSONL, `learning_curve.*`와 `test_pr_curves.*`가 생성된다. 저장본의 `policies.per_label`은 F1~F6 순으로 `[0.50, 0.66, 0.57, 0.91, 0.51, 0.46]`이다. 전체 Test 699건의 `test.per_label`은 Macro F1 0.8241, Micro F1 0.9089다.

## 7. Stage 2 TF-IDF + LR 비교

4단계의 동일한 분할을 사용해 여섯 개의 One-vs-Rest 분류기를 학습한다. 6단계와 같은 임계값 탐색 규칙을 사용하며 실제 값은 LR의 Validation 예측에서 정한다.

```powershell
& $py -m src.stage2_tfidf_lr --data $data --output $lr
```

`$lr`에 `model.joblib`, `run_config.json`, `thresholds.json`, `metrics.json`, `validation_predictions.jsonl`, `test_predictions.jsonl`이 생성된다. `test.per_label`의 Macro F1은 0.7680, Micro F1은 0.8823이다.

## 8. Binary IG 분석

5단계에서 만든 `$s1/distilbert/`, `core_csv/test.csv`, Test 예측, 데이터 기록과 학습 설정·지표가 필요하다. `0.50` 기준 TP·TN·FP·FN에서 각 최대 5건을 선정하고 발표 사례를 추가한다.

```powershell
& $py -m src.binary_ig_evaluation --stage1 $s1 --output "$ig/binary-attribution" --device $device
```

`binary-attribution/`의 `selection.json`, `attributions.jsonl`, `case_notes.json`, `summary.json`, `heatmaps.html`을 확인한다. 저장본은 발표 사례 `core:test:0`이 FP 표본과 겹쳐 기록 21개, 고유 입력 20건이다.

## 9. Per-label IG와 Evidence Alignment

4단계의 확정 입력·근거와 6단계의 체크포인트, 설정, 유형별 임계값, 분할별 예측이 필요하다. 수치 오차를 점검하고 Validation 파일럿과 Test 전체 평가를 각각 실행한다. 최종 검산은 세 폴더를 모두 읽는다.

```powershell
& $py -m src.validate_integrated_gradients --data $data --checkpoint "$s2/checkpoint" --output "$ig/numerical-validation" --device $device
& $py -m src.evidence_alignment --data $data --stage2-run $s2 --split validation --limit-per-label 10 --output "$ig/evidence-pilot" --device $device
& $py -m src.evidence_alignment --data $data --stage2-run $s2 --split test --output "$ig/evidence-test" --device $device
```

- `numerical-validation/`의 `attributions.jsonl`과 `summary.json`에서 적분 단계별 오차와 가중치 불변성을 확인한다.
- `evidence-pilot/`과 `evidence-test/`에는 `pair_manifest.json`, `pairs.jsonl`, `summary.json`, `heatmaps.html`이 생성된다. 파일럿 60쌍, Test 1,329쌍이다. Test의 `macro`에서 IG AP 0.4654, Random AP 0.3040, 차이 +0.1614를 확인한다.

## 10. Token Masking 평가

9단계 Test의 `pair_manifest.json`·`pairs.jsonl`과 같은 Stage 2 체크포인트가 필요하다. IG, 참조 근거, 무작위 조건에 같은 마스킹 개수를 적용한다.

```powershell
& $py -m src.faithfulness --ig-results "$ig/evidence-test" --checkpoint "$s2/checkpoint" --output "$ig/faithfulness" --device $device
```

`faithfulness/`에 `settings.json`, `pairs.jsonl`, `summary.json`, `metrics.csv`, `masking_curves.png`가 생성된다. 1,329쌍 × 4개 요청 비율(5·10·20·30%)로 총 5,316행이다.

## 11. 교차 중복 검사와 End-to-End 평가

먼저 5단계의 `core_csv/`와 `dataset.json`, 4단계의 확정 입력, MiniLM으로 교차 중복 후보를 생성한다. 저장소의 검토 규칙으로 제외 그룹을 확정한다.

```powershell
& $py -m src.cross_dataset_overlap --stage1 $s1 --stage2 $data --candidates "$ov/candidates.jsonl" --embedding-model $mini
& $py -m src.cross_dataset_overlap --candidates "$ov/candidates.jsonl" --rules "$rules/stage1_piatlas_overlap_rule.json" --output "$ov/review.json"
```

`review.json`의 제외 그룹은 PIAtlas `curated-group:curated:3330` 한 개, Core 정상 0개다. 두 모델의 체크포인트·실행 설정·임계값·Test 예측과 9단계 `evidence-test/pair_manifest.json`을 함께 사용해 통합 평가를 실행한다.

```powershell
& $py -m src.end_to_end_evaluation --stage1 $s1 --stage2 $s2 --frozen-split $data --ig-results "$ig/evidence-test" --overlap "$ov/review.json" --output $e2e --device $device
```

`$e2e`의 `piatlas_attack_predictions.jsonl`에는 제외 표시를 포함한 699건, `core_benign_predictions.jsonl`에는 정상 390건이 저장된다. `summary.json`의 **`cohorts.independent`**에서 제외 후 결과를 확인한다.

| 경로 | 저장본 대조값 |
|---|---|
| `piatlas_attack.validation_f1.standalone` | 공격 698건, Macro F1 0.8241, Micro F1 0.9088 |
| `piatlas_attack.validation_f1.gated` | 대표 0.48, 681건 통과·17건 누락, Macro F1 0.8147, Micro F1 0.9001, F3 Recall 56.52% |
| `piatlas_attack.fixed_0.5.gated` | 비교 0.50, 676건 통과·22건 누락, Macro F1 0.8092, Micro F1 0.8975, F3 Recall 52.17% |
| `core_benign.validation_f1` | 정상 390건 중 14건 오탐, FPR 3.59% |

기존 저장본은 `primary_gate`가 `fixed_0.5`인 상태로 두 조건을 모두 기록했다. 새 실행은 `validation_f1`을 대표로 표시한다. 실제 임계값은 `stage1_thresholds.validation_f1`에서 확인한다.

## 12. 최종 검산 및 시각화

4~11단계의 표준 경로에서 저장된 결과를 읽는다. 기존 검산 폴더가 있으면 새 경로에 쓴다.

```powershell
$review = "artifacts/overall/final-review"
if (Test-Path $review) { $review = "artifacts/overall/check-" + (Get-Date -Format yyyyMMdd-HHmmss) }
& $py -m src.verify_experiments --artifacts artifacts --frozen-split $data --output "$review/verification.json"
if ($LASTEXITCODE -ne 0) { throw "Verification failed" }
$result = Get-Content -Raw "$review/verification.json" | ConvertFrom-Json
if ($result.splits_and_classifiers.stage2_tfidf_lr -ne "passed") { throw "Check step 7" }
& $py -m src.representative_heatmaps --artifacts artifacts --output $review
Invoke-Item "$review/representative_heatmaps.html"
```

`verification.json`의 `status`와 `splits_and_classifiers.stage2_tfidf_lr`가 모두 `passed`인지 확인한다. 검산기는 저장된 분할과 예측, 임계값, IG 순위, 마스킹 및 통합 지표 간 일치 여부를 검사한다. 제출 수치와의 비교에는 [결과 브리핑](reports/results_briefing.md)을 사용한다.

`heatmap_selection.json`에서 선정한 사례와 `representative_heatmaps.html`을 확인한다. 주황색은 대상 출력을 높이는 방향, 파란색은 낮추는 방향이며 밑줄은 PIAtlas 근거다.

## 선택 사항 · 학습한 두 모델로 단건 추론

5~6단계의 체크포인트와 임계값을 사용한다. `text`를 바꿔 실행할 수 있다. CPU에서 통합 평가의 Validation 선정 조건을 적용한다.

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

저장 모델에서 정상 문장 `core:test:0`은 `attack_score 0.8073 ATTACK`, `labels ['F1']`로 오탐된다. 두 번째 모델의 F1 유형 점수는 0.9812다. 정상 판정이면 2차 모델은 호출하지 않는다. 재학습 시 값은 달라질 수 있다.
