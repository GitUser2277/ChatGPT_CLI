"""Gemma-3n MLX analyzer wrapper.

This provides a minimal interface to run local VLM inference with MLX. It
assumes an installed environment with ``mlx-vlm`` supporting Gemma models.

If unavailable, the function returns a structured message explaining that
vision is not available.
"""

from __future__ import annotations

import json
import os
import re
import sys
import warnings
from contextlib import contextmanager
from typing import Dict, Optional
from PIL import Image  # type: ignore


@contextmanager
def suppress_output():
    """Context manager to suppress stdout/stderr and warnings."""
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        old_disable_progress = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS")
        
        try:
            sys.stdout = devnull
            sys.stderr = devnull
            os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            if old_disable_progress is None:
                os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
            else:
                os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = old_disable_progress


def analyze_image_with_gemma(
    *,
    image_path: str,
    ocr_text: str,
    model_dir: Optional[str],
    question: str = "",
) -> Dict[str, str]:
    """Analyze an image with Gemma-3n (MLX) and return a structured result.

    The result includes ``summary``, ``answer`` (question focused), ``evidence``
    with supporting snippets, and ``extracted_text`` from OCR. If MLX is
    unavailable, a helpful fallback summary is returned.
    """

    try:
        # Real MLX VLM usage: load model and processor, then generate.
        with suppress_output():
            from mlx_vlm import load, generate  # type: ignore
    except Exception:
        return {
            "summary": (
                "Vision not available (mlx-vlm not installed). Using "
                "OCR-only"
            ),
            "answer": "",
            "evidence": "",
            "extracted_text": ocr_text or "",
            "raw": "",
        }

    model_id = (
        model_dir if model_dir else "mlx-community/gemma-3n-E4B-it-4bit"
    )

    try:
        with suppress_output():
            model, processor = load(model_id)
    except Exception as exc:  # noqa: BLE001
        return {
            "summary": f"Failed to load Gemma-3n model: {exc}",
            "answer": "",
            "evidence": "",
            "extracted_text": ocr_text or "",
            "raw": "",
        }

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        return {
            "summary": f"Failed to open image: {exc}",
            "answer": "",
            "evidence": "",
            "extracted_text": ocr_text or "",
            "raw": "",
        }

    try:
        # Import MLX-VLM's chat template utility
        from mlx_vlm.prompt_utils import apply_chat_template  # type: ignore

        question_clean = question.strip()
        instructions = [
            "You are a meticulous vision-language analyst. Read every axis,"
            " legend, and label carefully. If OCR text is provided, use it"
            " for fine-grained reading.",
        ]
        base_json_instruction = (
            "Return your findings as JSON with keys 'answer', 'summary', and "
            "'evidence'. 'answer' must be a single, precise sentence that "
            "directly responds to the user question, including units and time "
            "periods for numeric values. 'summary' should capture relevant "
            "context beyond the answer. 'evidence' should quote the exact "
            "chart labels, legends, or OCR snippets you relied on (one per "
            "line, or empty if none)."
        )
        if question_clean:
            instructions.append(
                "User question to answer using the image:\n" + question_clean
            )
            instructions.append(
                base_json_instruction
                + " Focus only on the series, category, or timeframe named in "
                "the question. If the chart lacks the requested information, "
                "set 'answer' to 'Unknown' and explain why in 'summary'."
            )
        else:
            instructions.append(
                base_json_instruction
                + " No specific question was asked, so let 'answer' capture "
                "the primary takeaway from the image."
            )

        instructions.append(
            "When citing evidence, include both the label (e.g., '2Q15 Net "
            "sales') and the numeric value if available."
        )
        instructions.append(f"OCR text (may be empty):\n{ocr_text}")
        user_message = "\n\n".join(instructions)

        # Format prompt using MLX-VLM's chat template
        formatted_prompt = apply_chat_template(
            processor,
            model.config,
            user_message,
            num_images=1
        )

        # Generate with properly formatted prompt and image as list
        output = generate(
            model,
            processor,
            formatted_prompt,
            [image],  # Pass image as list
            max_tokens=512,
            temperature=0.2,
        )
        # Extract just the text from the GenerationResult object
        if hasattr(output, "text"):
            raw_output = output.text.strip()
        else:
            raw_output = str(output).strip()
    except Exception as exc:  # noqa: BLE001
        raw_output = f"Gemma-3n inference failed: {exc}"

    def _strip_code_fence(text: str) -> str:
        text = text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].startswith("```"):
                return "\n".join(lines[1:-1]).strip()
        return text

    cleaned_output = _strip_code_fence(raw_output)
    answer_text = ""
    summary_text = ""
    evidence_text = ""

    try:
        parsed = json.loads(cleaned_output)
    except Exception:
        parsed = None

    if isinstance(parsed, dict):
        answer_text = str(parsed.get("answer", "") or "").strip()
        summary_text = str(parsed.get("summary", "") or "").strip()
        evidence_text = str(parsed.get("evidence", "") or "").strip()

    def _extract_section_fallback(text: str) -> Dict[str, str]:
        sections: Dict[str, str] = {}
        current_key: Optional[str] = None
        buffer: list[str] = []
        pattern = re.compile(r"^(Answer|Summary|Evidence)\s*:\s*(.*)", re.IGNORECASE)
        for raw_line in text.splitlines():
            line = raw_line.rstrip()
            match = pattern.match(line)
            if match:
                if current_key and buffer:
                    sections[current_key] = "\n".join(buffer).strip()
                current_key = match.group(1).lower()
                start_content = match.group(2).strip()
                buffer = [start_content] if start_content else []
            else:
                if current_key is not None:
                    buffer.append(line.strip())
        if current_key and buffer:
            sections[current_key] = "\n".join(buffer).strip()
        return sections

    if not (answer_text and summary_text):
        sections = _extract_section_fallback(raw_output)
        if not answer_text:
            answer_text = sections.get("answer", answer_text)
        if not summary_text:
            summary_text = sections.get("summary", summary_text)
        if not evidence_text:
            evidence_text = sections.get("evidence", evidence_text)

    summary_text = (summary_text or raw_output).strip()
    if not answer_text:
        if question_clean:
            answer_text = raw_output.strip()
        else:
            answer_text = summary_text

    return {
        "summary": summary_text,
        "answer": answer_text.strip(),
        "evidence": evidence_text.strip(),
        "extracted_text": ocr_text or "",
        "raw": raw_output,
    }
