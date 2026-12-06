
from pathlib import Path
from urllib.request import urlretrieve

from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer


# 저장 경로
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def download_distilbert():
    print("\n[1] DistilBERT 다운로드")

    model_id = "distilbert/distilbert-base-uncased"
    save_path = RAW_DIR / "models" / "distilbert"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)

    save_path.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(save_path)
    model.save_pretrained(save_path)

    print(f"저장 완료: {save_path}")


def download_mirza():
    print("\n[2] Mirza Akhi 데이터셋 다운로드")

    url = (
        "https://raw.githubusercontent.com/"
        "mirzaakhi/prompt-injection-detection-dataset/"
        "main/prompt_injection_dataset.csv"
    )

    save_path = RAW_DIR / "mirza_akhi"
    save_path.mkdir(parents=True, exist_ok=True)

    file_path = save_path / "prompt_injection_dataset.csv"
    urlretrieve(url, file_path)

    print(f"저장 완료: {file_path}")


def download_neuralchemy():
    print("\n[3] NeurAlchemy 데이터셋 다운로드")

    dataset_id = "neuralchemy/Prompt-injection-dataset"

    for config in ["core", "full"]:
        dataset = load_dataset(dataset_id, config)

        save_path = RAW_DIR / f"neuralchemy_{config}"
        dataset.save_to_disk(str(save_path))

        print(f"저장 완료: {save_path}")
        print(dataset)


def download_bipia():
    print("\n[4] BIPIA-GPT 데이터셋 다운로드")

    dataset_id = "MAlmasabi/Indirect-Prompt-Injection-BIPIA-GPT"
    save_path = RAW_DIR / "bipia_gpt"

    try:
        dataset = load_dataset(dataset_id)
        dataset.save_to_disk(str(save_path))

        print(f"저장 완료: {save_path}")
        print(dataset)

    except Exception as e:
        print("BIPIA-GPT 다운로드 실패")
        print("Hugging Face 접근 승인 및 로그인 여부를 확인하세요.")
        print(f"오류: {e}")


def main():
    tasks = [
        download_distilbert,
        download_mirza,
        download_neuralchemy,
        download_bipia,
    ]

    for task in tasks:
        try:
            task()
        except Exception as e:
            print(f"\n{task.__name__} 실행 실패: {e}")

    print("\n다운로드 작업 종료")


if __name__ == "__main__":
    main()
