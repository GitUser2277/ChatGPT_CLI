"""Interactive ChatGPT CLI application.

Minimal REPL that works with OpenAI-compatible servers (e.g., LM Studio)
using the /v1/chat/completions endpoint. It is dependency-light and will
run as long as ``requests`` is available.
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Dict, List, Optional, Tuple
import os.path
import json

import requests

# Suppress common warnings that clutter the CLI
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*torchvision.*")
warnings.filterwarnings("ignore", message=".*resume_download.*")
warnings.filterwarnings("ignore", module="huggingface_hub")
warnings.filterwarnings("ignore", module="transformers")

# Disable HuggingFace progress bars globally
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

try:  # Optional, used only if available and enabled
    from rich.console import Console
    from rich.markdown import Markdown
except Exception:  # noqa: BLE001
    Console = None  # type: ignore
    Markdown = None  # type: ignore


DEFAULT_HISTORY_PATH = os.environ.get(
    "CHATGPT_CLI_HISTORY_PATH",
    os.path.join("local_dev", "chat_history.json"),
)


def _print(text: str, *, use_rich: bool, is_markdown: bool = False) -> None:
    """Print text with optional Rich formatting.

    Args:
        text: Text to print
        use_rich: Whether to use Rich formatting
        is_markdown: Whether to render text as markdown (only with Rich)
    """
    if use_rich and Console is not None:
        console = Console()
        if is_markdown and Markdown is not None:
            console.print(Markdown(text))
        else:
            console.print(text)
    else:
        print(text)


def _status(message: str, *, use_rich: bool) -> None:
    """Render lightweight status updates so the user sees backend progress."""
    if use_rich and Console is not None:
        Console().print(f"[cyan]{message}[/cyan]")
    else:
        print(f"[status] {message}")


def _get_llm_settings(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    llm = (config or {}).get("llm", {})
    return {
        "temperature": llm.get("temperature", 0.7),
        "max_tokens": llm.get("max_tokens", -1),
        "timeout": llm.get("timeout", 300),
    }


def _build_payload(
    *,
    messages: List[Dict[str, Any]],
    model: str,
    cfg: Dict[str, Any],
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: str = "auto",
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": cfg["temperature"],
    }
    max_tok = cfg.get("max_tokens")
    if not isinstance(max_tok, int) or max_tok <= 0:
        max_tok = 512
    payload["max_tokens"] = max_tok
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice
    elif tool_choice and tool_choice != "auto":
        payload["tool_choice"] = tool_choice
    return payload


def _post_chat(
    *, base_url: str, payload: Dict[str, Any], timeout: int
) -> requests.Response:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return requests.post(url, json=payload, headers=headers, timeout=timeout)


def _history_path(config: Optional[Dict[str, Any]]) -> str:
    raw_path = (config or {}).get("history_path") or DEFAULT_HISTORY_PATH
    return os.path.expanduser(raw_path)


def _load_history(path: str) -> List[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [m for m in data if isinstance(m, dict)]
    except Exception:
        return []
    return []


def _save_history(path: str, messages: List[Dict[str, Any]]) -> bool:
    try:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(messages, f, ensure_ascii=False, indent=2)
        return True
    except Exception:
        return False


def _gemma_tool_schema() -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "gemma3n_analyze",
                "description": (
                    "Analyze a local image using MLX Gemma-3n. Use when the "
                    "user provides a local image path or requests image "
                    "analysis."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "image_path": {
                            "type": "string",
                            "description": (
                                "Absolute path to a local image file"
                            ),
                        },
                        "ocr_first": {
                            "type": "boolean",
                            "description": "Run OCR before Gemma-3n",
                            "default": True,
                        },
                    },
                    "required": ["image_path"],
                },
            },
        }
    ]


def _execute_tool_call(
    *,
    name: str,
    arguments_json: str,
) -> str:
    try:
        args = json.loads(arguments_json or "{}")
    except Exception:
        args = {}

    if name != "gemma3n_analyze":
        return json.dumps({"error": "Unknown tool"})

    image_path = str(args.get("image_path", ""))
    ocr_first = bool(args.get("ocr_first", True))

    if not image_path:
        return json.dumps({"error": "image_path is required"})

    try:
        from chatgpt_cli.vision.downloader import ensure_model_downloaded
        from chatgpt_cli.vision.ocr import extract_text_from_image
        from chatgpt_cli.vision.gemma_mlx import analyze_image_with_gemma
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"error": f"vision unavailable: {exc}"})

    model_dir = ensure_model_downloaded()
    ocr_text = ""
    if ocr_first:
        ocr_text = extract_text_from_image(image_path)

    result = analyze_image_with_gemma(
        image_path=image_path, ocr_text=ocr_text, model_dir=model_dir
    )

    # Truncate summary to avoid overwhelming the model
    summary = result.get("summary", "")
    if len(summary) > 300:
        summary = summary[:300] + "..."

    payload = {
        "image_path": image_path,
        "summary": summary,
        "ocr_text": result.get("extracted_text", ""),
    }
    return json.dumps(payload)


def main(
    *,
    base_url: str,
    model: str,
    config: Optional[Dict[str, Any]] = None,
    prompts_config: Optional[Dict[str, Any]] = None,  # unused in minimal REPL
    use_rich: bool = True,
    verbose: bool = False,
) -> int:
    del prompts_config  # unused in this minimal implementation

    settings = _get_llm_settings(config)
    base_system = (
        "You are a helpful assistant. When the user provides a local image "
        "path or requests image analysis, call the tool 'gemma3n_analyze' "
        "with the absolute path and ocr_first=true, then incorporate the "
        "tool result into your answer."
    )
    system_prompt = (config or {}).get("system_prompt") or base_system

    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    # Load persisted history
    hist_path = _history_path(config)
    history = _load_history(hist_path)
    if history:
        messages.extend(history)

    _print("Type /help for commands. Press Ctrl+C to exit.", use_rich=use_rich)

    while True:
        try:
            user_input = input("> ")
        except KeyboardInterrupt:
            _print("\nExiting...", use_rich=use_rich)
            return 0
        except EOFError:
            _print("\nExiting...", use_rich=use_rich)
            return 0

        text = user_input.strip()
        if not text:
            continue

        if text in {"/quit", "/exit"}:
            return 0

        if text == "/help":
            _print(
                "Commands:\n"
                "  /help  - Show this help\n"
                "  /reset - Clear the conversation\n"
                "  /exit  - Quit",
                use_rich=use_rich,
            )
            continue

        if text == "/reset":
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            # Clear persisted history
            _save_history(_history_path(config), [])
            _print("Conversation reset.", use_rich=use_rich)
            continue

        turn_start = len(messages)
        messages.append({"role": "user", "content": text})

        # Detect image paths in the user message and run vision pipeline.
        history_blocks: List[str] = []
        vision_renders: List[Tuple[str, bool]] = []
        try:
            import shlex
            try:
                tokens = shlex.split(text)
            except Exception:
                tokens = text.split()
            exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
            paths = [t for t in tokens if t.startswith(("/", "~", "."))]
            resolved: List[str] = []
            for p in paths:
                rp = os.path.expanduser(p)
                ext = os.path.splitext(rp)[1].lower()
                if os.path.exists(rp) and ext in exts:
                    resolved.append(rp)

            if resolved:
                _status(
                    "Detected local image reference; preparing Gemma-3n vision pipeline.",
                    use_rich=use_rich,
                )
                # Lazy imports to keep core flow light.
                try:
                    from chatgpt_cli.vision.ocr import (
                        extract_text_from_image,
                    )
                    from chatgpt_cli.vision.downloader import (
                        ensure_model_downloaded,
                    )
                    from chatgpt_cli.vision.gemma_mlx import (
                        analyze_image_with_gemma,
                    )
                except Exception as exc:
                    _status(
                        f"Vision pipeline unavailable: {exc}",
                        use_rich=use_rich,
                    )
                    resolved = []  # disable vision silently if imports fail

            if resolved:
                _status("Ensuring Gemma-3n weights are available...", use_rich=use_rich)
                model_dir = ensure_model_downloaded()
                if model_dir:
                    _status("Gemma-3n ready. Running analysis...", use_rich=use_rich)
                else:
                    _status(
                        "Gemma-3n weights unavailable; falling back to OCR-only summary.",
                        use_rich=use_rich,
                    )
                for img_path in resolved:
                    _status(f"Processing image: {img_path}", use_rich=use_rich)
                    ocr_text = extract_text_from_image(img_path)
                    result = analyze_image_with_gemma(
                        image_path=img_path,
                        ocr_text=ocr_text,
                        model_dir=model_dir,
                        question=text,
                    )
                    answer_full = result.get("answer", "")
                    summary_full = result.get("summary", "")
                    evidence_full = result.get("evidence", "")
                    max_display_chars = 2000
                    answer_display = answer_full or ""
                    summary_display = summary_full or ""
                    evidence_display = evidence_full or ""
                    if len(answer_display) > max_display_chars:
                        answer_display = answer_display[:max_display_chars] + "..."
                    if len(summary_display) > max_display_chars:
                        summary_display = summary_display[:max_display_chars] + "..."
                    if len(evidence_display) > max_display_chars:
                        evidence_display = evidence_display[:max_display_chars] + "..."
                    question_preview = text.strip()
                    if len(question_preview) > 300:
                        question_preview = question_preview[:300] + "..."
                    answer_display = answer_display or "(not available)"
                    evidence_display = evidence_display or ""
                    show_summary = bool(summary_display and summary_display != answer_display)
                    img_label = os.path.basename(img_path)
                    if use_rich and Markdown is not None:
                        display_md = (
                            f"### Vision answer • `{img_label}`\n\n"
                            f"**Answer:** {answer_display}"
                        )
                        if question_preview:
                            display_md += f"\n\n**Question:** {question_preview}"
                        if show_summary:
                            display_md += f"\n\n**Summary:** {summary_display}"
                        if evidence_display:
                            display_md += f"\n\n**Evidence:** {evidence_display}"
                        vision_renders.append((display_md, True))
                    else:
                        lines = [f"Vision answer ({img_label})", f"Answer: {answer_display}"]
                        if question_preview:
                            lines.append(f"Question: {question_preview}")
                        if show_summary:
                            lines.append(f"Summary: {summary_display}")
                        if evidence_display:
                            lines.append(f"Evidence: {evidence_display}")
                        vision_renders.append(("\n".join(lines), False))

                    raw_output = result.get("raw", "")
                    question_full = text.strip() or ""
                    history_lines = [
                        f"[Vision analysis for: {img_path}]",
                        f"Question: {question_full or '(none)'}",
                        f"Answer: {answer_full or '(not available)'}",
                        f"Summary: {summary_full or '(empty)'}",
                    ]
                    if evidence_full:
                        history_lines.append(f"Evidence: {evidence_full}")
                    if raw_output:
                        history_lines.append("Raw Gemma output:")
                        history_lines.append(raw_output)
                    history_blocks.append("\n".join(history_lines))

        except Exception:
            # Do not break chat if vision fails.
            pass

        if history_blocks:
            for render_text, is_md in vision_renders:
                _print(render_text, use_rich=use_rich, is_markdown=is_md)
            assistant_content = "\n\n".join(history_blocks)
            messages.append({"role": "assistant", "content": assistant_content})
            persist = [m for m in messages if m.get("role") != "system"]
            _save_history(hist_path, persist)
            continue

        tools = _gemma_tool_schema()
        payload = _build_payload(
            messages=messages, model=model, cfg=settings, tools=tools
        )
        _status("Contacting language model...", use_rich=use_rich)
        if verbose:
            _print("Sending request...", use_rich=use_rich)

        try:
            resp = _post_chat(
                base_url=base_url,
                payload=payload,
                timeout=settings["timeout"],
            )
        except requests.RequestException as exc:  # noqa: BLE001
            _print(f"Network error: {exc}", use_rich=use_rich)
            del messages[turn_start:]
            continue

        if resp.status_code != 200:
            _print(
                f"HTTP {resp.status_code}: {resp.text[:300]}",
                use_rich=use_rich,
            )
            del messages[turn_start:]
            continue

        try:
            data = resp.json()
        except Exception as exc:  # noqa: BLE001
            _print(f"Invalid JSON response: {exc}", use_rich=use_rich)
            del messages[turn_start:]
            continue

        choice = data.get("choices", [{}])[0]
        message = choice.get("message", {})
        content = message.get("content", "")
        tool_calls = message.get("tool_calls") or []
        # Back-compat with function_call schema
        if not tool_calls and "function_call" in message:
            fc = message.get("function_call") or {}
            tool_calls = [
                {
                    "id": "legacy-fc",
                    "type": "function",
                    "function": {
                        "name": fc.get("name", ""),
                        "arguments": fc.get("arguments", "{}"),
                    },
                }
            ]

        used_tools = bool(tool_calls)

        # Execute tool calls if present
        if tool_calls:
            pending_content = content or ""
            pending_tool_calls = tool_calls
            tool_failure = False

            while pending_tool_calls:
                # Preserve the assistant tool-call message for conversation history
                messages.append(
                    {
                        "role": "assistant",
                        "content": pending_content,
                        "tool_calls": pending_tool_calls,
                    }
                )

                for call in pending_tool_calls:
                    fn = (call.get("function") or {})
                    name = fn.get("name", "")
                    arguments = fn.get("arguments", "{}")
                    result_str = _execute_tool_call(
                        name=name, arguments_json=arguments
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id", ""),
                            "name": name,
                            "content": result_str,
                        }
                    )

                # After tool results, ask the LLM to continue
                payload = _build_payload(
                    messages=messages, model=model, cfg=settings, tools=tools
                )
                _status(
                    "Awaiting follow-up from language model after tool output...",
                    use_rich=use_rich,
                )
                try:
                    resp = _post_chat(
                        base_url=base_url,
                        payload=payload,
                        timeout=settings["timeout"],
                    )
                    data = resp.json()
                except Exception as exc:  # noqa: BLE001
                    _print(
                        f"Tool follow-up failed: {exc}",
                        use_rich=use_rich,
                    )
                    # Roll back this turn so the user can retry
                    del messages[turn_start:]
                    tool_failure = True
                    break

                choice = data.get("choices", [{}])[0]
                message = choice.get("message", {})
                pending_content = message.get("content", "") or ""

                pending_tool_calls = message.get("tool_calls") or []
                if not pending_tool_calls and "function_call" in message:
                    fc = message.get("function_call") or {}
                    pending_tool_calls = [
                        {
                            "id": "legacy-fc",
                            "type": "function",
                            "function": {
                                "name": fc.get("name", ""),
                                "arguments": fc.get("arguments", "{}"),
                            },
                        }
                    ]

            if tool_failure:
                continue

            content = pending_content

        if not content and used_tools:
            _status(
                "Requesting final response without additional tool calls...",
                use_rich=use_rich,
            )
            payload = _build_payload(
                messages=messages,
                model=model,
                cfg=settings,
                tools=None,
                tool_choice="none",
            )
            try:
                resp = _post_chat(
                    base_url=base_url,
                    payload=payload,
                    timeout=settings["timeout"],
                )
            except requests.RequestException as exc:  # noqa: BLE001
                _print(f"Network error: {exc}", use_rich=use_rich)
                del messages[turn_start:]
                continue

            if resp.status_code != 200:
                _print(
                    f"HTTP {resp.status_code}: {resp.text[:300]}",
                    use_rich=use_rich,
                )
                del messages[turn_start:]
                continue

            try:
                data = resp.json()
            except Exception as exc:  # noqa: BLE001
                _print(f"Invalid JSON response: {exc}", use_rich=use_rich)
                del messages[turn_start:]
                continue

            choice = data.get("choices", [{}])[0]
            message = choice.get("message", {})
            content = message.get("content", "")

        if not content:
            _print("Empty response.", use_rich=use_rich)
            del messages[turn_start:]
            continue

        messages.append({"role": "assistant", "content": content})
        _print(content, use_rich=use_rich, is_markdown=True)

        # Persist history after each turn (excluding system)
        persist = [m for m in messages if m.get("role") != "system"]
        _save_history(hist_path, persist)

    return 0
