from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import click

from .config import ConfigError, load_litellm_settings
from .engine import TranslationEngine
from .workflow import translate_book


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("input_epub", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--src-lang", "-s", default="en", show_default=True, help="Source language code")
@click.option("--dest-lang", "-d", default="ru", show_default=True, help="Destination language code")
@click.option("--output-dir", "-o", type=click.Path(path_type=Path), default=Path("translated"), show_default=True)
@click.option("--resume/--no-resume", default=True, show_default=True, help="Resume from the last saved progress")
@click.option("--batch-size", "-b", default=8, type=click.IntRange(1, None), show_default=True)
@click.option("--summarize/--no-summarize", default=False, show_default=True, help="Summarize before translation")
@click.option("--config", type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Path to a TOML config file")
@click.option("--litellm-provider", type=str, help="litellm provider alias (e.g. openai, azure, llamafile)")
@click.option("--litellm-model", type=str, help="litellm model identifier to use")
@click.option("--litellm-api-key", type=str, help="API key override; falls back to LITELLM_API_KEY env var if omitted")
@click.option("--litellm-api-base", type=str, help="Custom base URL for self-hosted deployments")
@click.option("--litellm-timeout", type=float, help="Request timeout in seconds")
def main(
    input_epub: Path,
    src_lang: str,
    dest_lang: str,
    output_dir: Path,
    resume: bool,
    batch_size: int,
    summarize: bool,
    config: Optional[Path],
    litellm_provider: Optional[str],
    litellm_model: Optional[str],
    litellm_api_key: Optional[str],
    litellm_api_base: Optional[str],
    litellm_timeout: Optional[float],
) -> None:
    """Translate an EPUB file via litellm-compatible models."""

    overrides = {
        "provider": litellm_provider,
        "model": litellm_model,
        "api_key": litellm_api_key,
        "api_base": litellm_api_base,
        "timeout": litellm_timeout,
    }

    try:
        litellm_settings = load_litellm_settings(config, overrides=overrides)
    except ConfigError as exc:
        raise click.ClickException(str(exc)) from exc

    engine = TranslationEngine(litellm_settings, lang_src=src_lang, lang_dst=dest_lang)

    output_path = asyncio.run(
        translate_book(
            engine,
            input_epub=input_epub,
            output_dir=output_dir,
            dest_lang=dest_lang,
            resume=resume,
            batch_size=batch_size,
            summarize=summarize,
        )
    )
    click.echo(f"Translation completed. Output saved to {output_path}")


if __name__ == "__main__":
    main()
