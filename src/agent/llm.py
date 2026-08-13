"""Provider-agnostic chat-model construction for the tool-calling agent.

The runtime model is chosen by environment variable, so the deployed app can be
repointed at a different provider or model without touching application code:

    LLM_PROVIDER=gemini              # gemini (default) | anthropic | openai
    LLM_MODEL=gemini-3.5-flash-lite  # blank -> the provider's default below
    GOOGLE_API_KEY=...               # or GEMINI_API_KEY

Default is Google Gemini on its free tier, which supports function calling without
requiring billing to be enabled. `openai` also covers any OpenAI-compatible endpoint
(Groq, Together, OpenRouter, a local vLLM) via `OPENAI_BASE_URL`, which is the
practical escape hatch if a free tier changes terms.

All three providers are reached through LangChain's chat-model interface, so the
agent's tool-calling loop is written once: `bind_tools()` normalises tool
declarations, and responses expose `.tool_calls` in the same shape regardless of
provider. Integration packages are imported lazily so that a missing optional
dependency degrades to the deterministic fallback instead of breaking startup.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProviderSpec:
    """How to construct one provider's LangChain chat model."""

    name: str
    module: str                       # pip-installed integration package
    class_name: str
    default_model: str
    key_envs: tuple[str, ...]         # checked in order
    model_kwarg: str = "model"
    extra_kwargs: dict[str, Any] = field(default_factory=dict)


PROVIDERS: dict[str, ProviderSpec] = {
    "gemini": ProviderSpec(
        name="gemini",
        module="langchain_google_genai",
        class_name="ChatGoogleGenerativeAI",
        # Verified live against this project's credential on 2026-08-13.
        #
        # NOT gemini-2.5-flash: although it still appears in ListModels, calling it
        # from a newly-created API key returns 404 "no longer available to new
        # users". A model being listed is therefore not evidence that it is callable.
        #
        # gemini-3.5-flash-lite was measured at ~1.4 s for a tool-calling round trip
        # versus 6.4 s for gemini-3.5-flash and 16.5 s for gemini-3.6-flash. Since
        # that latency stacks on top of ~2.4 s of retrieval, the lite model is the
        # right default for an interactive demo, and lite tiers carry the more
        # generous free quota. Any of gemini-3.5-flash, gemini-3.6-flash,
        # gemini-flash-latest or gemini-flash-lite-latest also work via LLM_MODEL.
        default_model="gemini-3.5-flash-lite",
        key_envs=("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    ),
    "anthropic": ProviderSpec(
        name="anthropic",
        module="langchain_anthropic",
        class_name="ChatAnthropic",
        default_model="claude-sonnet-4-5-20250929",
        key_envs=("ANTHROPIC_API_KEY",),
    ),
    "openai": ProviderSpec(
        name="openai",
        module="langchain_openai",
        class_name="ChatOpenAI",
        default_model="gpt-4o-mini",
        key_envs=("OPENAI_API_KEY",),
    ),
}

DEFAULT_PROVIDER = "gemini"


def configured_provider() -> ProviderSpec:
    """The provider named by `LLM_PROVIDER`, falling back to the default."""
    requested = os.getenv("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    spec = PROVIDERS.get(requested)
    if spec is None:
        log.warning(
            "unknown LLM_PROVIDER %r; expected one of %s. Using %r.",
            requested, ", ".join(PROVIDERS), DEFAULT_PROVIDER,
        )
        return PROVIDERS[DEFAULT_PROVIDER]
    return spec


def api_key_for(spec: ProviderSpec) -> str:
    """First non-empty key from the provider's accepted variable names."""
    for env in spec.key_envs:
        value = os.getenv(env, "").strip()
        if value:
            return value
    return ""


def configured_model(spec: ProviderSpec) -> str:
    return os.getenv("LLM_MODEL", "").strip() or spec.default_model


def llm_available() -> bool:
    """True when the configured provider has a usable API key."""
    return bool(api_key_for(configured_provider()))


def provider_label() -> str:
    """Short human-readable description for the UI sidebar."""
    spec = configured_provider()
    return f"{spec.name}:{configured_model(spec)}"


def build_chat_model(tools: list[Any]) -> Any:
    """Construct the configured chat model with `tools` bound.

    Raises on failure; callers are expected to fall back to deterministic routing.
    """
    spec = configured_provider()
    key = api_key_for(spec)
    if not key:
        raise RuntimeError(
            f"no API key for provider {spec.name!r}; "
            f"set one of {', '.join(spec.key_envs)}"
        )

    import importlib

    module = importlib.import_module(spec.module)
    cls = getattr(module, spec.class_name)

    kwargs: dict[str, Any] = {
        spec.model_kwarg: configured_model(spec),
        "temperature": 0,
        **spec.extra_kwargs,
    }

    # Each integration takes the key under a different name, and passing it
    # explicitly avoids depending on ambient environment state.
    if spec.name == "gemini":
        kwargs["google_api_key"] = key
        kwargs["max_output_tokens"] = 900
        # Some Gemini models use fixed sampling defaults and warn that temperature
        # is ignored. Harmless, but it would clutter deployment logs on every call.
        import warnings

        warnings.filterwarnings(
            "ignore", message=r".*fixed sampling defaults.*", category=UserWarning
        )
    elif spec.name == "anthropic":
        kwargs["api_key"] = key
        kwargs["max_tokens"] = 900
        kwargs["timeout"] = 45
    else:
        kwargs["api_key"] = key
        kwargs["max_tokens"] = 900
        base_url = os.getenv("OPENAI_BASE_URL", "").strip()
        if base_url:
            kwargs["base_url"] = base_url

    log.info("building chat model %s", provider_label())
    return cls(**kwargs).bind_tools(tools)
