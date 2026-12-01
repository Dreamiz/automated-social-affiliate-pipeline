"""Download the reproducible fastText language-ID model used by the NLP gate."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from urllib.request import urlretrieve


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "language_id" / "lid.176.ftz"
MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
MINIMUM_BYTES = 500_000

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Tải lại dù model đã tồn tại.")
    args = parser.parse_args()
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size >= MINIMUM_BYTES and not args.force:
        print(f"Model đã sẵn sàng: {MODEL_PATH} ({MODEL_PATH.stat().st_size:,} bytes)")
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, dir=MODEL_PATH.parent, suffix=".part") as handle:
        temporary_path = Path(handle.name)
    try:
        print(f"Đang tải language-ID model từ {MODEL_URL}")
        urlretrieve(MODEL_URL, temporary_path)
        if temporary_path.stat().st_size < MINIMUM_BYTES:
            raise RuntimeError("Model tải về quá nhỏ, từ chối dùng file không đầy đủ.")
        temporary_path.replace(MODEL_PATH)
        print(f"Đã lưu: {MODEL_PATH} ({MODEL_PATH.stat().st_size:,} bytes)")
    finally:
        temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
