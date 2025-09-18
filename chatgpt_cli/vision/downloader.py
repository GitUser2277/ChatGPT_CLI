"""Model downloader for MLX Gemma-3n via Hugging Face Hub.

Downloads model files to a local cache directory and returns the path.
Keeps dependencies minimal, using ``huggingface_hub`` only when present.
"""

from __future__ import annotations

import os
import warnings
from typing import Optional


DEFAULT_MODEL = "mlx-community/gemma-3n-E4B-it-4bit"


def ensure_model_downloaded(model_id: str = DEFAULT_MODEL) -> Optional[str]:
    """Ensure the model is cached locally and return its directory path.

    Returns None if ``huggingface_hub`` is not installed or download fails.
    """

    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except Exception:
        return None

    try:
        cache_dir = os.environ.get("HF_HOME")

        # Suppress huggingface_hub warnings and progress bars
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            
            # Set environment variable to disable progress bars
            old_disable = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS")
            os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
            
            try:
                local_path = snapshot_download(
                    repo_id=model_id,
                    local_files_only=False,
                    cache_dir=cache_dir,
                    resume_download=True,
                )
            finally:
                # Restore original environment
                if old_disable is None:
                    os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
                else:
                    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = old_disable
    except Exception:
        return None

    return local_path