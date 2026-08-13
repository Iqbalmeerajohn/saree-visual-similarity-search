"""Provider selection and configuration.

These tests need no API key and no network: they verify that the provider layer
resolves configuration correctly and fails safely, which is what makes the
deployment repointable by environment variable alone.
"""

from __future__ import annotations

import pytest

from src.agent.llm import (
    DEFAULT_PROVIDER,
    PROVIDERS,
    api_key_for,
    build_chat_model,
    configured_model,
    configured_provider,
    llm_available,
    provider_label,
)

ALL_KEY_ENVS = sorted({env for spec in PROVIDERS.values() for env in spec.key_envs})


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Start each test from a known-empty LLM configuration."""
    for name in ("LLM_PROVIDER", "LLM_MODEL", "OPENAI_BASE_URL", *ALL_KEY_ENVS):
        monkeypatch.delenv(name, raising=False)


def test_default_provider_is_gemini() -> None:
    """Gemini free tier supports function calling without billing enabled."""
    assert DEFAULT_PROVIDER == "gemini"
    assert configured_provider().name == "gemini"
    assert configured_model(configured_provider()) == "gemini-3.5-flash-lite"


def test_provider_is_selectable_by_env(monkeypatch) -> None:
    for name in PROVIDERS:
        monkeypatch.setenv("LLM_PROVIDER", name)
        assert configured_provider().name == name


def test_provider_selection_is_case_and_space_insensitive(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "  Anthropic ")
    assert configured_provider().name == "anthropic"


def test_unknown_provider_falls_back_to_default(monkeypatch) -> None:
    """A typo in a deployment secret must not take the app down."""
    monkeypatch.setenv("LLM_PROVIDER", "not-a-provider")
    assert configured_provider().name == DEFAULT_PROVIDER


def test_model_override_is_honoured(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "gemini-3.5-flash")
    assert configured_model(configured_provider()) == "gemini-3.5-flash"


def test_blank_model_override_uses_provider_default(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "   ")
    assert configured_model(configured_provider()) == "gemini-3.5-flash-lite"


def test_gemini_accepts_either_key_variable(monkeypatch) -> None:
    spec = PROVIDERS["gemini"]
    assert api_key_for(spec) == ""
    monkeypatch.setenv("GEMINI_API_KEY", "k2")
    assert api_key_for(spec) == "k2"
    monkeypatch.setenv("GOOGLE_API_KEY", "k1")
    assert api_key_for(spec) == "k1", "GOOGLE_API_KEY should take precedence"


def test_whitespace_only_key_is_treated_as_absent(monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "   ")
    assert api_key_for(PROVIDERS["gemini"]) == ""
    assert llm_available() is False


def test_llm_available_tracks_the_configured_provider(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
    assert llm_available() is False, "key is for a provider that is not selected"
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert llm_available() is True


def test_build_chat_model_raises_clearly_without_a_key() -> None:
    with pytest.raises(RuntimeError, match="no API key"):
        build_chat_model([])


def test_provider_label_is_informative(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert provider_label() == "gemini:gemini-3.5-flash-lite"


def test_tool_schemas_convert_to_gemini_function_declarations() -> None:
    """The real cross-provider risk, checked offline with no API key.

    Gemini declares functions with its own schema type rather than raw JSON Schema.
    This asserts the conversion succeeds and that the two things the tool design
    depends on survive it: the `emphasis` enum, and every field description (which
    is the only guidance the model gets about when to set a filter).
    """
    from langchain_core.tools import StructuredTool
    from langchain_google_genai._function_utils import (
        convert_to_genai_function_declarations,
    )

    from src.agent.tools import SareeSearchInput, TextSearchInput

    def _noop(**kwargs):
        return {}

    tools = [
        StructuredTool.from_function(
            func=_noop, name="search_similar_sarees",
            description="Find visually similar sarees for a provided image.",
            args_schema=SareeSearchInput,
        ),
        StructuredTool.from_function(
            func=_noop, name="search_catalogue_by_text",
            description="Search the saree catalogue using a text description.",
            args_schema=TextSearchInput,
        ),
    ]

    converted = convert_to_genai_function_declarations(tools)
    declarations = []
    for item in (converted if isinstance(converted, list) else [converted]):
        declarations.extend(getattr(item, "function_declarations", None) or [item])
    assert len(declarations) == 2

    seen_enum = False
    for declaration in declarations:
        as_dict = (
            declaration if isinstance(declaration, dict)
            else declaration.to_json_dict()
        )
        params = as_dict.get("parameters") or as_dict.get("parametersJsonSchema") or {}
        properties = params.get("properties") or {}
        assert properties, f"{as_dict.get('name')} lost its parameters"
        for name, prop in properties.items():
            assert "anyOf" not in prop, f"nullable union survived for {name}"
            assert prop.get("description"), f"description lost for {name}"
            if name == "emphasis":
                assert set(prop["enum"]) == {"balanced", "colour", "pattern", "fabric"}
                seen_enum = True
    assert seen_enum, "the emphasis enum did not survive conversion"


def test_every_provider_spec_is_well_formed() -> None:
    for name, spec in PROVIDERS.items():
        assert spec.name == name
        assert spec.module and spec.class_name
        assert spec.default_model
        assert spec.key_envs, f"{name} declares no API key variable"
