#!/usr/bin/env python3
"""Setup script to prepare Gemma-3n (MLX) and OCR prerequisites.

This script verifies Tesseract OCR, downloads the MLX VLM Gemma-3n model
from Hugging Face, and performs a lightweight load/generate warmup so the
first run of the CLI is fast.
"""

from __future__ import annotations

import shutil
import os
from typing import Optional


def check_tesseract() -> bool:
    return shutil.which("tesseract") is not None


def ensure_model(model_id: str) -> Optional[str]:
    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except Exception as exc:  # noqa: BLE001
        print(f"huggingface_hub not available: {exc}")
        return None

    try:
        cache_dir = os.environ.get("HF_HOME")
        local_path = snapshot_download(
            repo_id=model_id,
            local_files_only=False,
            cache_dir=cache_dir,
            resume_download=True,
        )
        return local_path
    except Exception as exc:  # noqa: BLE001
        print(f"Model download failed: {exc}")
        return None


def warmup_inference(model_id: str) -> bool:
    try:
        from mlx_vlm import load, generate  # type: ignore
    except Exception as exc:  # noqa: BLE001
        print(f"mlx_vlm not available: {exc}")
        return False

    try:
        model, processor = load(model_id)
        # Minimal dry run without image to exercise load path
        _ = generate(
            model,
            processor,
            prompt="Warmup run. Respond with 'ok'.",
            max_tokens=5,
            temperature=0.0,
        )
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"Warmup failed: {exc}")
        return False


def main() -> int:
    model_id = os.environ.get(
        "MLX_VLM_MODEL", "mlx-community/gemma-3n-E4B-it-4bit"
    )

    print("Checking Tesseract OCR...")
    if not check_tesseract():
        print(
            "Tesseract not found. Install via 'brew install tesseract' "
            "(macOS) or your OS package manager."
        )
        return 1

    print(f"Ensuring Gemma-3n model present: {model_id}")
    local_path = ensure_model(model_id)
    if not local_path:
        print("Failed to download or locate the model.")
        return 1
    print(f"Model cached at: {local_path}")

    print("Running warmup inference (no image)...")
    if not warmup_inference(model_id):
        print("Warmup failed. You can still try running the CLI.")
    else:
        print("Warmup succeeded.")

    print("Setup complete. You can now run run_chatgpt_cli.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
