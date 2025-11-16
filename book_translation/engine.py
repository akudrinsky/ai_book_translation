from __future__ import annotations

from typing import List, Sequence
import asyncio
import litellm

from .config import LitellmSettings


class TranslationEngine:
    """Thin wrapper around litellm chat completions."""

    _LANGUAGE_MAP = {
        "ru": "Russian",
        "en": "English",
        "de": "German",
        "fr": "French",
        "es": "Spanish",
        "it": "Italian",
        "ja": "Japanese",
        "zh": "Chinese",
    }

    def __init__(self, settings: LitellmSettings, lang_src: str, lang_dst: str):
        self.settings = settings
        self.lang_src = self._resolve_language(lang_src)
        self.lang_dst = self._resolve_language(lang_dst)

    def _resolve_language(self, code: str) -> str:
        return self._LANGUAGE_MAP.get(code.lower(), code)

    async def summarize_batch(self, texts: Sequence[str]) -> List[str]:
        return await self._run_batch(
            texts,
            prompt_template=(
                "Create a one-sentence summary of the following text "
                "that can seamlessly integrate with the rest of the book. "
                "Maintain the same style and tone. If the text does not make sense, "
                "write 'No summary': {text}"
            ),
        )

    async def translate_batch(self, texts: Sequence[str]) -> List[str]:
        return await self._run_batch(
            texts,
            prompt_template=(
                "Translate the following text from {src} to {dst} with no additional "
                "comments or clarifications. Respond only in the target language. "
                "Optimize for clarity and accuracy: {text}"
            ),
            translation=True,
        )

    async def _run_batch(
        self,
        texts: Sequence[str],
        *,
        prompt_template: str,
        translation: bool = False,
    ) -> List[str]:
        async def _run_single(text: str) -> str:
            prompt = prompt_template.format(text=text, src=self.lang_src, dst=self.lang_dst)
            messages = [{"role": "user", "content": prompt}]

            response = await self._completion(
                messages,
                temperature=0.0,
                max_tokens=1000 if translation else 400,
            )

            # If summarization produced an error marker, fallback to original text
            if not translation and response.lower().startswith("no summary"):
                return text
            return response

        tasks = [_run_single(text) for text in texts]
        return await asyncio.gather(*tasks)

    async def _completion(self, messages, **kwargs) -> str:
        params = {
            "model": self.settings.model,
            "messages": messages,
            **self.settings.extra,
            **kwargs,
        }
        if self.settings.provider:
            params["custom_llm_provider"] = self.settings.provider
        if self.settings.api_key:
            params["api_key"] = self.settings.api_key
        if self.settings.api_base:
            params["base_url"] = self.settings.api_base
        if self.settings.timeout:
            params["timeout"] = self.settings.timeout

        response = await litellm.acompletion(**params)
        choice = response.choices[0]
        message = getattr(choice, "message", {})
        if isinstance(message, dict):
            content = message.get("content", "")
        else:
            content = getattr(message, "content", "")
        return (content or "").strip()
