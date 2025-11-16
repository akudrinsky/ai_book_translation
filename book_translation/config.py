from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional
import os
import tomllib


@dataclass
class LitellmSettings:
    """Runtime parameters for litellm calls."""

    provider: str = "openai"
    model: str = "gpt-4o-mini"
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    timeout: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class ConfigError(RuntimeError):
    pass


def _load_file(path: Path) -> Mapping[str, Any]:
    try:
        with path.open("rb") as fp:
            return tomllib.load(fp)
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file '{path}' not found") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Config file '{path}' is not valid TOML: {exc}") from exc


def read_config(path: Optional[Path]) -> Mapping[str, Any]:
    if path is None:
        return {}
    return _load_file(path)


def build_litellm_settings(
    *,
    config_data: Mapping[str, Any],
    overrides: Mapping[str, Any],
    env: Mapping[str, str] | None = None,
) -> LitellmSettings:
    env = env or os.environ
    section = config_data.get("litellm", {}) if config_data else {}
    if not isinstance(section, MutableMapping):
        raise ConfigError("[litellm] section must be a table of key/value pairs")

    allowed = {"provider", "model", "api_key", "api_base", "timeout"}
    settings: Dict[str, Any] = {k: v for k, v in section.items() if k in allowed}
    extra: Dict[str, Any] = {
        k: v for k, v in section.items() if k not in allowed
    }

    for key, value in overrides.items():
        if value is None:
            continue
        if key in allowed:
            settings[key] = value
        else:
            extra[key] = value

    settings.setdefault("provider", "openai")
    settings.setdefault("model", "gpt-4o-mini")

    settings.setdefault("api_key", env.get("LITELLM_API_KEY"))
    settings.setdefault("api_base", env.get("LITELLM_API_BASE"))

    timeout_env = env.get("LITELLM_TIMEOUT")
    if settings.get("timeout") is None and timeout_env:
        try:
            settings["timeout"] = float(timeout_env)
        except ValueError as exc:
            raise ConfigError("Environment variable LITELLM_TIMEOUT must be numeric") from exc

    return LitellmSettings(
        provider=settings["provider"],
        model=settings["model"],
        api_key=settings.get("api_key"),
        api_base=settings.get("api_base"),
        timeout=settings.get("timeout"),
        extra=extra,
    )


def load_litellm_settings(
    config_path: Optional[Path],
    *,
    overrides: Mapping[str, Any],
) -> LitellmSettings:
    config = read_config(config_path)
    return build_litellm_settings(config_data=config, overrides=overrides)
