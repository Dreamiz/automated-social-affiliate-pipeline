"""Repair Qwen3-4B base weights when Hugging Face Xet cache is interrupted.

This uses the public ``resolve/main`` endpoint with HTTP Range resume because
some Windows/Xet combinations leave zero-byte blob files after an interruption.
"""

from __future__ import annotations

from pathlib import Path

import requests


PROJECT_DIR = Path(__file__).resolve().parent
HF_CACHE = Path("D:/HFCache/huggingface/hub/models--Qwen--Qwen3-4B")
BLOBS = HF_CACHE / "blobs"
FILES = {
    "model-00001-of-00003.safetensors": "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
    "model-00002-of-00003.safetensors": "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
    "model-00003-of-00003.safetensors": "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1",
}
CHUNK_SIZE = 8 * 1024 * 1024


def download(filename: str, blob_name: str) -> None:
    target = BLOBS / blob_name
    # The previous Xet attempt may leave an invalid zero-byte blob while the
    # filesystem reports a stale virtual size. Restart each known-corrupt blob
    # from its direct public URL rather than trusting that cache metadata.
    offset = 0
    headers: dict[str, str] = {}
    url = f"https://huggingface.co/Qwen/Qwen3-4B/resolve/main/{filename}"
    with requests.get(url, headers=headers, stream=True, timeout=(30, 120), allow_redirects=True) as response:
        response.raise_for_status()
        written = 0
        mode = "wb"
        with target.open(mode) as handle:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
                if written % (256 * 1024 * 1024) < CHUNK_SIZE:
                    print(f"{filename}: {written / 1024**3:.2f} GB", flush=True)
    print(f"Completed {filename}: {target.stat().st_size / 1024**3:.2f} GB", flush=True)


if __name__ == "__main__":
    BLOBS.mkdir(parents=True, exist_ok=True)
    for model_file, blob in FILES.items():
        download(model_file, blob)
    print("Qwen3-4B base repair completed.", flush=True)
