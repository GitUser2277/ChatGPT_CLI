# ChatGPT CLI: What if AI ran on your computer—no internet, 100% private?

Local-first CLI assistant that pairs GPT-OSS-20B (served through LM Studio) with Google's Gemma 3n vision model running on Apple's MLX stack. The goal is to show that a compelling multimodal workflow can live entirely on-device—no data center, no telemetry—while staying accessible from a terminal.

## Why This Project Exists

After years of leaning on hosted GPT, Gemini, and Claude deployments, the latest wave of open models finally feels competitive. GPT-OSS-20B delivers a solid text experience locally, and Gemma 3n provides a vision counterpart that can also run on-device. By orchestrating both models inside a simple CLI, the project proves that privacy-sensitive work (medical imaging, internal diagrams, confidential documents) no longer has to leave your machine. Today the stack is a research demo; tomorrow it can power serious offline assistants once the models mature.

## Highlights

- **All local, all offline** – Text and vision inference run on your hardware via LM Studio and MLX.
- **Tool-driven multimodality** – GPT-OSS handles the conversation and triggers Gemma 3n when an image path or image question appears.
- **OCR-enhanced perception** – Tesseract extracts text before Gemma sees the image, giving the vision model more context.
- **Terminal-native UX** – A Rich-powered interface (with plain-text fallback) that streams responses and keeps history tidy.
- **Configurable by design** – JSON config, environment variables, and CLI flags let you swap models or change behaviour quickly.
- **Document savvy** – Pipelines tuned for structured documents (resumes, invoices, IDs, receipts, business cards) plus generic scene understanding.

## System Overview

The CLI loops GPT-OSS and Gemma together:

```
User prompt ──> GPT-OSS (LM Studio) ──┐
                                     │
                        detects image │
                                     ▼
                         Gemma 3n (MLX) <── local image + OCR text
                                     │
                                     └─> GPT-OSS integrates findings
```

1. You chat with GPT-OSS via LM Studio's OpenAI-compatible `/v1/chat/completions` API.
2. The CLI auto-detects local image paths in the conversation or responds to tool calls.
3. OCR (Tesseract) runs first to capture embedded text.
4. Gemma 3n receives the image, OCR output, and question, then returns structured JSON.
5. GPT-OSS incorporates the vision summary and sends the final answer back to the terminal.

## Repository Layout

```
ChatGPT-CLI/
├── run_chatgpt_cli.py          # Launcher that boots the package and loads .env
├── chatgpt_cli/
│   ├── main.py                 # CLI entrypoint + argument parsing
│   ├── cli/app.py              # REPL, tool schema, history, image detection
│   ├── vision/
│   │   ├── gemma_mlx.py        # MLX Gemma integration + JSON parsing helpers
│   │   ├── ocr.py              # Tesseract wrapper
│   │   └── downloader.py       # HuggingFace snapshot download helper
│   └── config.py               # Default configs & prompt templates
├── examples/config.json        # Sample runtime configuration
├── prompts_config.json         # Prompt templates for advanced flows
├── local_dev/                  # Local-only artifacts (history, scratch tests, .env)
│   └── chat_history.json       # Persisted conversation log (created on demand)
├── .env.example                # Copy to .env to silence tokenizer warnings
├── setup_gemma_mlx.py          # Optional pre-flight setup / warmup script
└── lm-studio-tool-use-example.py # Separate demo: tool calling against Wikipedia
```

## Installation

### Prerequisites

- macOS with Apple Silicon (MLX currently targets M-series GPUs)
- Python 3.10+
- LM Studio (or another OpenAI-compatible server hosting GPT-OSS-20B)
- Homebrew-installed Tesseract OCR: `brew install tesseract`
- Hugging Face account (only required to download Gemma weights the first time)

### Install Python Dependencies

```bash
# From the repo root
python -m venv .venv
source .venv/bin/activate
pip install -e .[all]
```

### Prepare Vision Assets (optional but recommended)

```bash
python setup_gemma_mlx.py
```

The script checks for Tesseract, downloads `mlx-community/gemma-3n-E4B-it-4bit`, and performs a warmup inference so the first CLI call is fast. You can also let the CLI download/detect resources lazily on demand.

### Start Your Text Model

1. Launch LM Studio.
2. Download and load `openai/gpt-oss-20b` (or adjust the model setting).
3. Enable the local server (default `http://localhost:1234/v1`).
4. Verify the endpoint: `curl http://localhost:1234/v1/models`.

## Configuration

You can inline settings, pass JSON, or rely on environment variables.

### Example Config (`examples/config.json`)

```json
{
  "llm": {
    "base_url": "http://localhost:1234/v1",
    "model": "openai/gpt-oss-20b",
    "temperature": 0.7,
    "max_tokens": -1,
    "timeout": 300
  },
  "vision": {
    "model_id": "mlx-community/gemma-3n-E4B-it-4bit",
    "enable_ocr": true
  },
  "ui": {
    "use_rich": true,
    "show_pipeline_steps": true
  },
  "history_path": "local_dev/chat_history.json",
  "system_prompt": "You are a helpful AI assistant with vision capabilities."
}
```

### Environment Variables

```
export CHATGPT_CLI_BASE_URL="http://localhost:1234/v1"
export CHATGPT_CLI_MODEL="openai/gpt-oss-20b"
export MLX_VLM_MODEL="mlx-community/gemma-3n-E4B-it-4bit"
export CHATGPT_CLI_NO_RICH=false
```

Copy `.env.example` to `local_dev/.env` if you prefer to manage these toggles via a file that stays out of version control.

## Usage

```bash
# Activate your virtual environment first
source .venv/bin/activate

# Basic run
chatgpt-cli

# With explicit config files
chatgpt-cli --config examples/config.json --prompts-config prompts_config.json
```

The REPL understands several commands:

- `/help` – list commands
- `/reset` – clear conversation + history file
- `/exit` or `/quit` – leave the session

### Analyzing an Image

```
> Can you summarize this diagram? ~/Projects/ChatGPT-CLI/AI_Engineer_Diagram_Latent_Space.jpg
[status] Detected local image reference; preparing Gemma-3n vision pipeline.
[status] Gemma-3n ready. Running analysis...
```

The CLI prints a markdown summary (when Rich is available) and persists a detailed record—including raw Gemma output—to `local_dev/chat_history.json` for inspection (the directory is created on demand and ignored by git).

### Tool-Calling Flow

GPT-OSS receives a tool definition named `gemma3n_analyze`. If the model reasons that it needs vision, it emits a tool call. The CLI executes Gemma locally, feeds the JSON back, and asks GPT-OSS to finish the answer. This keeps the text model aware of the vision context while staying offline.

## Vision Pipeline Details

1. **Path detection** – `chatgpt_cli/cli/app.py` tokenises your prompt and checks for existing image files.
2. **OCR** – `chatgpt_cli/vision/ocr.py` runs Tesseract to capture embedded text.
3. **Model prep** – `chatgpt_cli/vision/downloader.py` ensures Gemma weights are cached (using `huggingface_hub`).
4. **Inference** – `chatgpt_cli/vision/gemma_mlx.py` loads Gemma via `mlx_vlm`, applies a JSON-oriented prompt, and combines OCR + question context.
5. **Summaries** – The function returns answer/summary/evidence strings plus the raw model output for transparency. Large fields are truncated only for display—history keeps the full response.

## Offline & Privacy Story

Everything runs on your machine. Once the models are downloaded, you can disconnect from the internet. This matters for:

- Clinicians reviewing sensitive charts without sending PHI to the cloud.
- Analysts exploring internal financial decks (the AWS example from the demo).
- Researchers wanting reproducible, self-contained agent workflows.

The current implementation is a prototype, but it demonstrates the path toward trustworthy, local-first assistants built on open models.

## Known Limitations

- Gemma 3n still struggles with dense charts and fine-grained numeric questions—it may mix up years or misread axes.
- Apple MLX restricts vision inference to macOS on Apple Silicon today; porting to Windows/Linux requires swapping the backend.
- Large images increase inference time; pre-cropping helps.
- OCR quality depends on Tesseract languages installed (English by default).

## Roadmap Ideas

1. Swap-in alternative local LLM backends (Ollama, llama.cpp servers) without touching the CLI flow.
2. Add structured prompt refinement using `prompts_config.json` (currently loaded but unused in the minimal REPL).
3. Improve chart reasoning via specialised prompts or lightweight finetuning.
4. Package Gemma models per-platform and automate dependency checks.
5. Surface richer telemetry in the UI (latency, token counts, confidence signals).

## Development Notes

- Run tests: `pytest`
- Static assets (`AI_Engineer_Diagram_Latent_Space.jpg`, `aws_graph.png`) mirror the demo showcased in the video transcript.
- The repo includes `lm-studio-tool-use-example.py` as a separate showcase of LM Studio tool calling for Wikipedia lookups—it is not required by the main CLI.

## Troubleshooting

- **LM Studio connection** – Ensure the server is running and reachable via `curl http://localhost:1234/v1/models`.
- **Gemma download** – Set `HF_HOME` if you want a custom cache path. The CLI will fall back to OCR-only summaries when the model is unavailable.
- **Tesseract missing** – Install via Homebrew or your package manager; without it the pipeline still runs but loses text extraction.
- **Rich missing** – The CLI falls back to plain text output, so install `rich` for the best experience.

## License

This project is licensed under the MIT License. See the `LICENSE` file
for details.
