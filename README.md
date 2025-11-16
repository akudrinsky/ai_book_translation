# Book Translation

Translate entire EPUB books using any [litellm](https://github.com/BerriAI/litellm)-compatible model, whether it is a closed-source API such as OpenAI or a self-hosted deployment exposed through the OpenAI protocol.

## Requirements

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) for dependency management and execution
- Access to a litellm-supported model (API key or local endpoint)

## Setup

```bash
# Install dependencies
uv sync
```

All commands below assume they are executed inside this repository.

## Configuration

Runtime parameters for litellm can be supplied via a TOML file, environment variables, or CLI flags. When all three are present the precedence is: CLI > config file > environment.

Example `litellm.toml`:

```toml
[litellm]
provider = "openai"           # Any provider alias supported by litellm
model = "gpt-4o-mini"         # Model identifier
api_key = "sk-YOUR-KEY"       # Optional if provided via env
api_base = "https://api.openai.com/v1"
timeout = 60
# Extra keys are passed straight to litellm.acompletion
max_output_tokens = 2048
```

Ready-to-use samples live in `configs/`:

- `configs/local_gemma3.toml` – points to a self-hosted OpenAI-compatible endpoint exposing `gemma-3-12b`.
- `configs/openai_gpt5_mini.toml` – OpenAI GPT-5 Mini over the public API.
- `configs/gemini_flash.toml` – Google Gemini 2.5 Flash via the Gemini API.

Environment fallbacks:

- `LITELLM_API_KEY` – used when `api_key` is not provided
- `LITELLM_API_BASE` – used when `api_base` is omitted
- `LITELLM_TIMEOUT`  – used when `timeout` is omitted

For a self-hosted deployment (for example a local [OpenAI-compatible server](https://github.com/BerriAI/litellm#supported-providers)), set `provider = "openai"`, point `api_base` to your endpoint, and supply the matching API key.

## Usage

```bash
uv run translate-book path/to/book.epub \
  --src-lang en --dest-lang es \
  --config litellm.toml \
  --batch-size 8 --summarize
```

Key options:

- `--src-lang` / `--dest-lang` – ISO-639-1 or friendly language tokens
- `--resume / --no-resume` – resume from the last progress snapshot (default: resume)
- `--summarize` – summarize each paragraph before translation to speed up reading
- `--litellm-provider`, `--litellm-model`, `--litellm-api-key`, `--litellm-api-base`, `--litellm-timeout` – override config/env values directly from the CLI

Progress files and per-paragraph outputs are saved to `translated/<bookname>_paragraphs`. Final EPUB exports follow the `{original}_{dest_lang}.epub` naming scheme.

## Developing

```bash
# Format + lint (if you add tooling)
uv run python -m compileall book_translation
```

## Troubleshooting

- Run with `UV_LOG=debug` to inspect dependency resolution issues
- Enable litellm debug logging via `export LITELLM_LOG=debug` to inspect HTTP calls
