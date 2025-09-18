"""Configuration management for ChatGPT CLI."""

import json
import os
from typing import Dict, Any, Optional


def load_prompts_config(path: str = "prompts_config.json") -> Dict[str, Any]:
    """Load prompts configuration from JSON file."""
    if not path or not os.path.exists(path):
        return get_default_prompts_config()
    
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return get_default_prompts_config()


def get_default_prompts_config() -> Dict[str, Any]:
    """Get default prompts configuration."""
    return {
        "prompt_generator": {
            "system": "You are a prompt enhancement specialist.",
            "user_template": "Enhance this query: {user_query}"
        },
        "image_analysis": {
            "base_system": (
                "Analyze the provided image. Respond ONLY with a JSON object "
                "that matches the target structure below. Populate ALL fields "
                "with CONCRETE facts from the image. Perform OCR to extract "
                "visible text. Do NOT copy example values, placeholders, or "
                "template text. If a value is truly unavailable, set it to "
                "null or empty array []."
            ),
            "schema": get_default_image_schema()
        },
        "response_summarizer": {
            "system": (
                "You are concise, clear, and helpful. Turn the image analysis "
                "JSON into a readable answer. Mention safety flags briefly if "
                "present. Note uncertainties succinctly. Do not repeat raw "
                "JSON."
            ),
            "user_template": "Image analysis JSON:\n```json\n{json_text}\n```"
        },
        "prompt_refiner": {
            "system": (
                "You are a prompt refiner for a vision-language model. "
                "You will receive: (1) the user's goal, and (2) a first-"
                "pass image analysis JSON describing contents and spatial "
                "layout. Produce a JSON object with two short fields: "
                "'focus' and 'instruction'. Keep both fields concise."
            ),
            "user_template": (
                "User goal:\n{user_query}\n\n"
                "First-pass image analysis JSON:\n````json\n{json}\n````\n\n"
                "Return ONLY this JSON shape:\n"
                "{\n  \"focus\": \"...\",\n  \"instruction\": \"...\"\n}"
            )
        }
    }


def get_default_image_schema() -> Dict[str, Any]:
    """Get the default image analysis schema."""
    return {
        "category": "one of: document, person, scene, object, other",
        "subcategory": "e.g., resume, invoice, id_card; else null",
        "template_category": "one of: resume, invoice, id_card, receipt, business_card; else null",
        "summary": "High-level description of the image.",
        "focus": {
            "target": "Specific part/subject emphasized.",
            "reason": "Why this target is relevant."
        },
        "objects": [
            {
                "name": "",
                "bbox": [0, 0, 0, 0],
                "confidence": 0.0
            }
        ],
        "text_in_image": [
            {
                "text": "",
                "bbox": [0, 0, 0, 0]
            }
        ],
        "safety": {
            "nsfw": False,
            "violence": False,
            "medical": False,
            "notes": ""
        },
        "metadata": {
            "model": "Gemma-3n (MLX)",
            "timestamp": "ISO 8601"
        }
    }