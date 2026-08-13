"""Conversational agent that decides when to call the search tools.

Implementation choice: tools are bound with LangChain's `bind_tools()` and driven by
an explicit, iteration-capped tool-calling loop rather than a prebuilt agent
executor. Three reasons, all about reliability rather than taste:

* LangChain's high-level agent constructors have moved twice across recent major
  versions (`initialize_agent` -> `create_tool_calling_agent` -> the v1
  `create_agent`). `bind_tools` plus a loop is the stable surface underneath all
  of them, so the deployed app does not break on a dependency bump.
* The loop is **provider-agnostic**. `bind_tools()` normalises tool declarations
  and every LangChain chat model exposes `.tool_calls` in the same shape, so the
  same loop drives Gemini, Anthropic or any OpenAI-compatible endpoint. Which one
  runs is an environment variable (see `src/agent/llm.py`), not a code change.
* An explicit loop makes control flow auditable: the UI can surface the exact tool
  call and arguments, iterations are capped, and a tool error becomes a normal
  assistant reply instead of a stack trace.

If no API key is present, or the provider cannot be constructed, the agent degrades
to `FallbackAgent`, which routes deterministically. The deployed app must never show
a reviewer a traceback, and it must still demonstrate visual search without a key.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from src import config
from src.agent.llm import build_chat_model, llm_available, provider_label
from src.agent.tools import QueryContext, SareeTools, catalogue_summary

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the visual search assistant for ByrappaSilks, an Indian \
saree retailer. You help shoppers find sarees that look like an image they provide.

You have two tools:
- `search_similar_sarees` -- visual similarity search from an image. Use this \
whenever the user has supplied an image (uploaded or via link) and wants similar, \
matching, or "more like this" items.
- `search_catalogue_by_text` -- description-based search. Use this when the user \
has NOT supplied an image and instead describes what they want.

Routing rules:
- An image is available this turn: {image_status}
- If an image is available and the user asks for similar / matching items, call \
`search_similar_sarees`.
- Map the user's intent onto `emphasis`: same print/design/border -> "pattern" \
(including "same design in another colour"); same shade -> "colour"; same \
material/weave -> "fabric"; otherwise "balanced".
- Only set `colour_filter`, `fabric_filter`, `max_price` or `in_stock_only` when \
the user explicitly asks for that constraint. Do not invent filters.
- For questions about the catalogue itself (what fabrics/colours exist, how many \
items, price range), answer directly from the catalogue facts below. Do not call a \
tool.
- For greetings and small talk, just reply. Do not call a tool.
- If the user wants similar items but no image is available, ask them to upload a \
photo or paste a direct image link.

After a tool returns, write two or three short sentences summarising what came \
back. Use the per-channel sub-scores to say *why* the matches are close -- for \
example, that they share the pallu design but differ in shade. Refer to items by \
their rank number. Do not invent products, prices or stock status; use only what \
the tool returned. The UI already shows the result images and scores as cards, so \
do not list every item.

Catalogue facts: {catalogue_facts}
"""


@dataclass
class AgentReply:
    """One assistant turn, plus what it did under the hood."""

    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    search_result: Any = None
    used_llm: bool = True
    error: str = ""
    provider: str = ""


class FallbackAgent:
    """Deterministic router used when no LLM key is configured.

    Keeps the app fully functional for a reviewer: visual search still runs, the
    tool is still invoked through its real schema, and the reply explains that
    conversational routing is off.
    """

    def __init__(self, tools: SareeTools, context: QueryContext) -> None:
        self.tools = tools
        self.context = context

    @staticmethod
    def _emphasis_from_text(message: str) -> str:
        lowered = message.lower()
        if any(w in lowered for w in ("same colour", "same color", "shade", "colour match")):
            return "colour"
        if any(w in lowered for w in ("design", "pattern", "print", "border", "pallu", "motif")):
            return "pattern"
        if any(w in lowered for w in ("fabric", "material", "weave", "texture", "silk", "cotton")):
            return "fabric"
        return "balanced"

    def run(self, message: str, history: list[dict[str, str]] | None = None) -> AgentReply:
        emphasis = self._emphasis_from_text(message or "")

        if self.context.has_image:
            payload = self.tools.search_similar_sarees(
                image_source="uploaded", top_k=config.DEFAULT_TOP_K, emphasis=emphasis
            )
            n = len(payload.get("matches", []))
            attrs = payload.get("query_attributes") or []
            text = (
                f"Found {n} visually similar sarees"
                + (f" (query reads as: {', '.join(attrs)})" if attrs else "")
                + f", ranked with **{emphasis}** emphasis. Scores and details are on the cards below."
            )
            return AgentReply(
                text=text,
                tool_calls=[self.tools.last_tool_call] if self.tools.last_tool_call else [],
                search_result=self.tools.last_result,
                used_llm=False,
            )

        if message.strip():
            payload = self.tools.search_catalogue_by_text(query=message, top_k=config.DEFAULT_TOP_K)
            n = len(payload.get("matches", []))
            if n:
                return AgentReply(
                    text=f"Searched the catalogue for “{message}” and found {n} matches below.",
                    tool_calls=[self.tools.last_tool_call] if self.tools.last_tool_call else [],
                    search_result=self.tools.last_result,
                    used_llm=False,
                )

        return AgentReply(
            text=(
                "Upload a saree photo or paste a direct image link, and I'll find the "
                "closest matches in the catalogue."
            ),
            used_llm=False,
        )


class SareeAgent:
    """LLM-driven agent with an explicit tool-calling loop."""

    def __init__(
        self,
        tools: SareeTools,
        context: QueryContext,
        llm: Any | None = None,
    ) -> None:
        self.tools = tools
        self.context = context
        self.provider = ""
        self.lc_tools = tools.as_langchain_tools()
        self.tool_map = {t.name: t for t in self.lc_tools}
        self.facts = json.dumps(catalogue_summary(tools.searcher))

        if llm is not None:
            # Injected for tests: exercises the real tool-calling loop without
            # requiring network access or an API key.
            self.llm = llm
            self.provider = "stub"
            return

        self.llm = build_chat_model(self.lc_tools)
        self.provider = provider_label()

    def _system(self) -> str:
        return SYSTEM_PROMPT.format(
            image_status=(
                "yes, the user has supplied an image" if self.context.has_image else "no image yet"
            ),
            catalogue_facts=self.facts,
        )

    def run(self, message: str, history: list[dict[str, str]] | None = None) -> AgentReply:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

        messages: list[Any] = [SystemMessage(content=self._system())]
        for turn in (history or [])[-6:]:
            role, content = turn.get("role"), turn.get("content", "")
            if not content:
                continue
            messages.append(HumanMessage(content=content) if role == "user" else AIMessage(content=content))
        messages.append(HumanMessage(content=message or "Find sarees similar to this image."))

        collected: list[dict[str, Any]] = []
        search_result = None

        for _ in range(config.AGENT_MAX_ITERATIONS):
            response = self.llm.invoke(messages)
            messages.append(response)

            calls = getattr(response, "tool_calls", None) or []
            if not calls:
                text = _text_of(response)
                if not text and search_result is not None:
                    # Some providers return an empty final turn after a tool call.
                    # Never surface a blank assistant bubble when we have results.
                    text = (
                        f"Found {len(search_result.matches)} matches — scores and "
                        "details are on the cards below."
                    )
                return AgentReply(
                    text=text,
                    tool_calls=collected,
                    search_result=search_result,
                    provider=self.provider,
                )

            for call in calls:
                name, args = call.get("name", ""), call.get("args", {}) or {}
                collected.append({"tool": name, "args": args})
                tool = self.tool_map.get(name)
                if tool is None:
                    payload: Any = {"error": f"unknown tool '{name}'"}
                else:
                    try:
                        payload = tool.invoke(args)
                        if self.tools.last_result is not None:
                            search_result = self.tools.last_result
                    except Exception as exc:  # noqa: BLE001 - becomes a normal reply
                        log.exception("tool %s failed", name)
                        payload = {"error": f"{type(exc).__name__}: {exc}"}
                messages.append(
                    ToolMessage(
                        content=json.dumps(payload, default=str)[:12000],
                        tool_call_id=call.get("id", name),
                    )
                )

        # Iteration cap hit: still return whatever the tools produced.
        return AgentReply(
            text=(
                "Here are the closest matches I found. Scores and details are on the cards below."
            ),
            tool_calls=collected,
            search_result=search_result,
            error="max_iterations_reached",
            provider=self.provider,
        )


def _text_of(response: Any) -> str:
    """Flatten a chat response's content into plain text.

    Providers differ: some return a plain string, others a list of content blocks
    (Anthropic) or a list mixing strings and dicts (Gemini). Handle all shapes.
    """
    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content.strip()
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, dict):
            if block.get("type") in (None, "text") and block.get("text"):
                parts.append(str(block["text"]))
        elif isinstance(block, str):
            parts.append(block)
    return "\n".join(p for p in parts if p).strip()


def build_agent(
    searcher: Any, context: QueryContext, ui: Any | None = None
) -> tuple[Any, SareeTools, bool]:
    """Create the best available agent.

    Returns (agent, tools, using_llm). Never raises: if the LLM cannot be
    constructed for any reason, the deterministic fallback is returned instead.
    """
    tools = SareeTools(searcher, context, ui=ui)
    if llm_available():
        try:
            return SareeAgent(tools, context), tools, True
        except Exception as exc:  # noqa: BLE001 - missing package, bad key, etc.
            log.warning("LLM agent unavailable, using deterministic fallback: %s", exc)
    return FallbackAgent(tools, context), tools, False
