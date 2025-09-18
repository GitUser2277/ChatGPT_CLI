"""CLI entrypoint for ChatGPT CLI.

This provides a minimal runnable interface that delegates to the
application logic when available. It keeps options simple and PEP 8
compliant while ensuring the console script works under uv/pip.
"""

from __future__ import annotations

import argparse
import json
import os


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chatgpt-cli",
        description=(
            "ChatGPT CLI with optional vision support. Works with LM "
            "Studio or any OpenAI-compatible server."
        ),
    )

    parser.add_argument(
        "--base-url",
        dest="base_url",
        default=os.environ.get(
            "CHATGPT_CLI_BASE_URL", "http://localhost:1234/v1"
        ),
        help="Base URL for OpenAI-compatible API.",
    )

    parser.add_argument(
        "--model",
        dest="model",
        default=os.environ.get("CHATGPT_CLI_MODEL", "openai/gpt-oss-20b"),
        help="Model name to use.",
    )

    parser.add_argument(
        "--config",
        dest="config",
        default=None,
        help="Path to config.json file.",
    )

    parser.add_argument(
        "--prompts-config",
        dest="prompts_config",
        default=None,
        help="Path to prompts_config.json file.",
    )

    parser.add_argument(
        "--no-rich",
        action="store_true",
        dest="no_rich",
        help="Disable Rich UI rendering.",
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        dest="verbose",
        help="Enable verbose logging.",
    )

    return parser


def _load_json(path: str | None) -> dict | None:
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to read {path}: {exc}")
        return None


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    config = _load_json(args.config)
    prompts_cfg = _load_json(args.prompts_config)

    try:
        # Defer import so basic --help works without optional deps.
        from chatgpt_cli.cli.app import main as app_main  # type: ignore
    except Exception:  # noqa: BLE001
        # Fall back to a simple stub informing how to proceed.
        if args.verbose:
            print("chatgpt_cli.cli.app.main not found. Running stub mode.")

        print(
            "ChatGPT CLI is installed. To start interactive chat, ensure "
            "LM Studio (or compatible) is running and the internal "
            "application entrypoint 'chatgpt_cli.cli.app:main' exists."
        )

        print(
            f"Using base URL: {args.base_url}\n"
            f"Model: {args.model}\n"
            f"Config loaded: {bool(config)}\n"
            f"Prompts config loaded: {bool(prompts_cfg)}\n"
            f"Rich UI: {not args.no_rich}"
        )
        return 0

    return int(
        app_main(
            base_url=args.base_url,
            model=args.model,
            config=config,
            prompts_config=prompts_cfg,
            use_rich=not args.no_rich,
            verbose=args.verbose,
        )
        or 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
