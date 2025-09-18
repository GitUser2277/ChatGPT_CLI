#!/usr/bin/env python3
"""Simple launcher script for ChatGPT CLI."""

import sys
import os

# Add the current directory to Python path so we can import chatgpt_cli
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Load simple key=value pairs from a local .env if present so warnings can be silenced.
# This avoids bringing in external dependencies like python-dotenv.
def _candidate_env_paths() -> list[str]:
    root = os.path.dirname(os.path.abspath(__file__))
    return [
        os.path.join(root, ".env"),
        os.path.join(root, "local_dev", ".env"),
    ]


def _load_env() -> None:
    for env_path in _candidate_env_paths():
        if not os.path.exists(env_path):
            continue
        try:
            with open(env_path, "r", encoding="utf-8") as env_file:
                for line in env_file:
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#"):
                        continue
                    if "=" not in stripped:
                        continue
                    key, value = stripped.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip("\"'")
                    if key and key not in os.environ:
                        os.environ[key] = value
        except Exception:
            # Swallow errors silently; the CLI can run without .env variables.
            pass
        else:
            break


_load_env()

try:
    from chatgpt_cli.main import main
    raise SystemExit(main())
except ImportError as exc:
    print(f"Error importing ChatGPT CLI: {exc}")
    print("Make sure all dependencies are installed:")
    print(
        "  pip install requests rich mlx-vlm pillow pytesseract "
        "huggingface-hub"
    )
    import traceback
    traceback.print_exc()
    raise SystemExit(1)
except Exception as exc:
    print(f"Error running ChatGPT CLI: {exc}")
    import traceback
    traceback.print_exc()
    raise SystemExit(1)
