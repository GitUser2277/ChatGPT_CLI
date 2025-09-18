"""OCR utilities using Tesseract.

Requires ``pytesseract`` and ``Pillow`` to be installed. If they are not
available, functions will return empty results with helpful messages.
"""

from __future__ import annotations

from typing import Optional  # noqa: F401


def extract_text_from_image(path: str) -> str:
    """Extract text from an image file using Tesseract.

    Returns an empty string if PIL/pytesseract are unavailable or an error
    occurs. This function intentionally avoids raising exceptions to keep
    the CLI interactive.
    """

    try:
        from PIL import Image  # type: ignore
        import pytesseract  # type: ignore
    except Exception:
        return ""

    try:
        image = Image.open(path)
    except Exception:
        return ""

    try:
        text = pytesseract.image_to_string(image)
    except Exception:
        return ""

    return text.strip()
