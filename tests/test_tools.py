"""Tool schemas, tool execution and the agent's tool-calling loop."""

from __future__ import annotations

import json
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from src.agent.agent import FallbackAgent, SareeAgent
from src.agent.tools import (
    QueryContext,
    SareeSearchInput,
    SareeSearchOutput,
    SareeTools,
    TextSearchInput,
    catalogue_summary,
)
from tests.conftest import needs_index

pytestmark = needs_index


# --------------------------------------------------------------------------- #
# Schema validation
# --------------------------------------------------------------------------- #


def test_input_schema_defaults_are_sane() -> None:
    args = SareeSearchInput()
    assert args.image_source == "uploaded"
    assert args.emphasis == "balanced"
    assert args.colour_filter == "" and args.fabric_filter == ""
    assert args.max_price == 0
    assert args.in_stock_only is False, "must not silently hide most of the catalogue"


def test_optional_fields_are_not_nullable_types() -> None:
    """Nullable fields serialise to `anyOf: [type, null]`, which Gemini's
    function-calling schema converter rejects. Optional filters must therefore be a
    single primitive type with a sentinel default, so the schema stays portable
    across every provider the agent can be pointed at."""
    for model in (SareeSearchInput, TextSearchInput):
        schema = model.model_json_schema()
        for name, prop in schema["properties"].items():
            assert "anyOf" not in prop, f"{model.__name__}.{name} is a nullable union"
            assert prop.get("type") != "null", f"{model.__name__}.{name} is null-typed"


def test_input_schema_rejects_bad_emphasis_and_top_k() -> None:
    with pytest.raises(ValidationError):
        SareeSearchInput(emphasis="sparkly")
    with pytest.raises(ValidationError):
        SareeSearchInput(top_k=0)
    with pytest.raises(ValidationError):
        SareeSearchInput(top_k=500)


def test_every_field_carries_a_description_for_the_llm() -> None:
    """Field docs are what the model actually reads; an undocumented field is a bug."""
    for model in (SareeSearchInput, TextSearchInput):
        for name, field in model.model_fields.items():
            assert field.description, f"{model.__name__}.{name} has no description"


def test_output_schema_exposes_per_channel_subscores() -> None:
    fields = SareeSearchOutput.model_fields
    assert {"query_summary", "weights_used", "matches", "query_attributes"} <= set(fields)
    from src.agent.tools import SareeMatchOut

    assert {"semantic_score", "tile_score", "colour_score", "attribute_score"} <= set(
        SareeMatchOut.model_fields
    )


# --------------------------------------------------------------------------- #
# Tool execution
# --------------------------------------------------------------------------- #


@pytest.fixture()
def bundle(searcher, query_image):
    context = QueryContext()
    context.set(query_image, "test")
    return SareeTools(searcher, context), context


def test_tool_returns_serialisable_payload_with_matches(bundle) -> None:
    tools, _ = bundle
    payload = tools.search_similar_sarees(image_source="uploaded", top_k=5)
    json.dumps(payload, default=str)                      # must be LLM-transmissible
    assert len(payload["matches"]) == 5
    assert payload["matches"][0]["rank"] == 1
    assert set(payload["weights_used"]) == {"semantic", "tile", "colour", "attribute"}
    for match in payload["matches"]:
        assert 0.0 <= match["score"] <= 1.0
        assert match["product_url"].startswith("http")


def test_tool_records_its_own_call_for_ui_transparency(bundle) -> None:
    tools, _ = bundle
    tools.search_similar_sarees(image_source="uploaded", top_k=6, emphasis="pattern")
    assert tools.last_tool_call["tool"] == "search_similar_sarees"
    assert tools.last_tool_call["args"]["emphasis"] == "pattern"


def test_tool_reports_missing_image_without_raising(searcher) -> None:
    tools = SareeTools(searcher, QueryContext())
    payload = tools.search_similar_sarees(image_source="uploaded")
    assert payload["matches"] == []
    assert payload["note"] == "no_image_available"
    assert "upload" in payload["query_summary"].lower()


def test_tool_handles_a_bad_url_gracefully(searcher) -> None:
    tools = SareeTools(searcher, QueryContext())
    payload = tools.search_similar_sarees(
        image_source="https://byrappasilk.in/storage/uploads/definitely-not-real.webp"
    )
    assert payload["matches"] == []
    assert payload["note"].startswith("image_load_failed")


def test_tool_rejects_non_http_schemes(searcher) -> None:
    tools = SareeTools(searcher, QueryContext())
    for bad in ("file:///etc/passwd", "ftp://example.com/a.jpg"):
        payload = tools.search_similar_sarees(image_source=bad)
        # Either treated as 'not a URL' (no image) or explicitly rejected; never a raise.
        assert payload["matches"] == []
        assert payload["note"] in {"no_image_available"} or payload["note"].startswith(
            "image_load_failed"
        )


def test_text_tool_returns_matches(bundle) -> None:
    tools, _ = bundle
    if not tools.searcher.encoder.text_available:
        pytest.skip("text tower unavailable")
    payload = tools.search_catalogue_by_text(query="red silk saree with zari border", top_k=4)
    assert len(payload["matches"]) <= 4
    assert tools.last_tool_call["tool"] == "search_catalogue_by_text"


def test_filters_flow_through_the_tool(bundle) -> None:
    tools, _ = bundle
    payload = tools.search_similar_sarees(
        image_source="uploaded", top_k=6, fabric_filter="organza"
    )
    meta = tools.searcher.index.metadata.set_index("sku")
    for match in payload["matches"]:
        rows = meta.loc[[match["sku"]]]
        assert any("organza" in list(f) for f in rows["fabrics"])


def test_langchain_tool_wrappers_expose_the_schema(bundle) -> None:
    tools, _ = bundle
    lc = tools.as_langchain_tools()
    assert {t.name for t in lc} == {"search_similar_sarees", "search_catalogue_by_text"}
    for tool in lc:
        assert tool.description and len(tool.description) > 60
        assert tool.args_schema is not None
    schema = lc[0].args_schema.model_json_schema()
    assert "emphasis" in schema["properties"]
    assert schema["properties"]["emphasis"]["default"] == "balanced"


def test_catalogue_summary_is_factual(searcher) -> None:
    facts = catalogue_summary(searcher)
    assert facts["n_images"] == len(searcher.index.metadata)
    assert facts["n_designs"] <= facts["n_images"]
    assert facts["top_fabrics"] and facts["top_colours"]
    assert facts["price_range_inr"][0] <= facts["price_range_inr"][1]


# --------------------------------------------------------------------------- #
# Agent loop, driven by a stub LLM
# --------------------------------------------------------------------------- #


class StubMessage:
    """Mimics the parts of an Anthropic response the agent reads."""

    def __init__(self, content: str = "", tool_calls: list[dict[str, Any]] | None = None) -> None:
        self.content = content
        self.tool_calls = tool_calls or []


class StubLLM:
    """Replays a scripted sequence of model turns, recording what it was asked."""

    def __init__(self, script: list[StubMessage]) -> None:
        self.script = list(script)
        self.calls: list[list[Any]] = []

    def invoke(self, messages: list[Any]) -> StubMessage:
        self.calls.append(messages)
        return self.script.pop(0) if self.script else StubMessage("done")


def make_agent(searcher, context, script) -> tuple[SareeAgent, SareeTools]:
    tools = SareeTools(searcher, context)
    agent = SareeAgent(tools, context, llm=StubLLM(script))
    return agent, tools


def test_agent_executes_a_tool_call_then_summarises(searcher, query_image) -> None:
    """Exercises the real loop: tool_calls -> tool execution -> ToolMessage -> reply."""
    context = QueryContext()
    context.set(query_image, "test")
    script = [
        StubMessage(tool_calls=[{
            "name": "search_similar_sarees",
            "args": {"image_source": "uploaded", "top_k": 5, "emphasis": "pattern"},
            "id": "call_1",
        }]),
        StubMessage(content="Here are five close matches sharing the pallu design."),
    ]
    agent, tools = make_agent(searcher, context, script)
    reply = agent.run("find sarees with the same design")

    assert reply.text.startswith("Here are five")
    assert reply.tool_calls[0]["tool"] == "search_similar_sarees"
    assert reply.tool_calls[0]["args"]["emphasis"] == "pattern"
    assert reply.search_result is not None
    assert len(reply.search_result.matches) == 5

    # The tool result must have been fed back as a ToolMessage on the second turn.
    second_turn = agent.llm.calls[1]
    assert any(type(m).__name__ == "ToolMessage" for m in second_turn)


def test_agent_answers_without_a_tool_when_none_is_needed(searcher) -> None:
    context = QueryContext()
    agent, tools = make_agent(searcher, context, [StubMessage(content="Hello! Upload a photo.")])
    reply = agent.run("hi there")
    assert reply.tool_calls == []
    assert tools.last_tool_call is None
    assert "Hello" in reply.text


def test_agent_survives_a_tool_error(searcher, query_image, monkeypatch) -> None:
    """A tool exception must become a normal reply, never a traceback."""
    context = QueryContext()
    context.set(query_image, "test")
    script = [
        StubMessage(tool_calls=[{
            "name": "search_similar_sarees",
            "args": {"image_source": "uploaded"},
            "id": "c1",
        }]),
        StubMessage(content="Sorry, something went wrong with the search."),
    ]
    agent, tools = make_agent(searcher, context, script)
    monkeypatch.setattr(
        tools.searcher, "search_by_image",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    reply = agent.run("find similar")
    assert "Sorry" in reply.text


def test_agent_handles_an_unknown_tool_name(searcher) -> None:
    context = QueryContext()
    script = [
        StubMessage(tool_calls=[{"name": "teleport", "args": {}, "id": "c1"}]),
        StubMessage(content="I cannot do that."),
    ]
    agent, _ = make_agent(searcher, context, script)
    reply = agent.run("teleport me")
    assert "cannot" in reply.text.lower()


def test_agent_respects_the_iteration_cap(searcher, query_image) -> None:
    """A model that loops forever must terminate with a usable answer."""
    context = QueryContext()
    context.set(query_image, "test")
    looping = [
        StubMessage(tool_calls=[{
            "name": "search_similar_sarees", "args": {"image_source": "uploaded"}, "id": f"c{i}",
        }])
        for i in range(10)
    ]
    agent, _ = make_agent(searcher, context, looping)
    reply = agent.run("find similar")
    assert reply.error == "max_iterations_reached"
    assert reply.search_result is not None


def test_system_prompt_states_image_availability(searcher, query_image) -> None:
    """The routing rule depends on this flag being accurate."""
    empty = QueryContext()
    with_image = QueryContext()
    with_image.set(query_image, "test")

    agent_a, _ = make_agent(searcher, empty, [StubMessage(content="x")])
    agent_b, _ = make_agent(searcher, with_image, [StubMessage(content="x")])
    assert "no image yet" in agent_a._system()
    assert "has supplied an image" in agent_b._system()


# --------------------------------------------------------------------------- #
# Deterministic fallback (no API key)
# --------------------------------------------------------------------------- #


def test_fallback_runs_visual_search_when_an_image_is_present(searcher, query_image) -> None:
    context = QueryContext()
    context.set(query_image, "test")
    tools = SareeTools(searcher, context)
    reply = FallbackAgent(tools, context).run("find similar sarees")

    assert reply.used_llm is False
    assert reply.search_result is not None and reply.search_result.matches
    assert reply.tool_calls and reply.tool_calls[0]["tool"] == "search_similar_sarees"


@pytest.mark.parametrize(
    "message,expected",
    [
        ("same design and border please", "pattern"),
        ("I want the same shade", "colour"),
        ("similar fabric and weave", "fabric"),
        ("show me similar ones", "balanced"),
    ],
)
def test_fallback_infers_emphasis_from_wording(
    searcher, query_image, message: str, expected: str
) -> None:
    context = QueryContext()
    context.set(query_image, "test")
    tools = SareeTools(searcher, context)
    FallbackAgent(tools, context).run(message)
    assert tools.last_tool_call["args"]["emphasis"] == expected


def test_fallback_without_image_falls_back_to_text_search(searcher) -> None:
    context = QueryContext()
    tools = SareeTools(searcher, context)
    reply = FallbackAgent(tools, context).run("green organza saree")
    assert reply.used_llm is False
    assert isinstance(reply.text, str) and reply.text


def test_fallback_with_no_image_and_no_message_prompts_the_user(searcher) -> None:
    context = QueryContext()
    tools = SareeTools(searcher, context)
    reply = FallbackAgent(tools, context).run("   ")
    assert "upload" in reply.text.lower()
