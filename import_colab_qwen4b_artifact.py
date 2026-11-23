"""Import the ZIP downloaded from the Colab Qwen3-4B QLoRA notebook.

Usage:
    python import_colab_qwen4b_artifact.py C:\\Users\\JUN\\Downloads\\qwen3-4b_uit_qlora.zip
"""

from __future__ import annotations

import argparse
import zipfile
from datetime import datetime
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DESTINATION = PROJECT_DIR / "outputs" / "qwen3-4b_uit_qlora"


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Colab Qwen3-4B QLoRA artifact into project outputs.")
    parser.add_argument("archive", type=Path, help="ZIP file downloaded from Colab")
    args = parser.parse_args()

    archive = args.archive.resolve()
    if not archive.is_file() or archive.suffix.lower() != ".zip":
        raise FileNotFoundError(f"Không tìm thấy file ZIP: {archive}")

    if DESTINATION.exists():
        suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = DESTINATION.with_name(f"{DESTINATION.name}_backup_{suffix}")
        DESTINATION.rename(backup)
        print(f"Đã sao lưu output cũ: {backup}")

    DESTINATION.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zip_file:
        zip_file.extractall(DESTINATION)
    print(f"Imported Colab artifact: {DESTINATION}")


if __name__ == "__main__":
    main()
