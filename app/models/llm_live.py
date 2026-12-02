"""Live frontier-model implementation.

One underlying provider, one model instance per role. Live mode deliberately does
not carry per-role prompt differences here — those belong to the node, not the
transport.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from app.config.providers import LayerMode
from app.config.settings import Settings
from app.models.errors import ProviderUnavailable


class LiveLLMFactory:
    mode = LayerMode.LIVE

    def __init__(self, settings: Settings):
        self._settings = settings
        self._model = self._build()

    def _build(self) -> BaseChatModel:
        provider = self._settings.frontier_provider
        kwargs: dict[str, object] = {
            "model": self._settings.frontier_model,
            "api_key": self._settings.frontier_api_key,
            "temperature": 0.0,
            "timeout": self._settings.frontier_timeout_s,
            "max_tokens": self._settings.frontier_max_tokens,
        }
        if self._settings.frontier_base_url:
            kwargs["base_url"] = self._settings.frontier_base_url

        if provider == "anthropic":
            try:
                from langchain_anthropic import ChatAnthropic
            except ImportError as exc:
                raise ProviderUnavailable(
                    "langchain-anthropic is not installed; run `uv pip install langchain-anthropic`"
                ) from exc
            return ChatAnthropic(**kwargs)  # type: ignore[arg-type]

        if provider == "openai":
            try:
                from langchain_openai import ChatOpenAI
            except ImportError as exc:
                raise ProviderUnavailable(
                    "langchain-openai is not installed; run `uv pip install langchain-openai`"
                ) from exc
            return ChatOpenAI(**kwargs)  # type: ignore[arg-type]

        raise ProviderUnavailable(f"unsupported frontier provider: {provider}")

    def for_role(self, role: str) -> BaseChatModel:
        return self._model


__all__ = ["LiveLLMFactory"]
