"""Callable search tools with explicit input/output schemas.

The assignment's closing hint is that "the tool schema the LLM calls, and the
quality of what it returns, decide the outcome", so the schema here is treated as
a first-class deliverable rather than glue.

Three schema decisions worth naming:

* `emphasis` is a closed enum, not raw float weights. An LLM reliably maps "same
  design but in blue" onto `emphasis="pattern", colour_filter="blue"`, and is
  unreliable at inventing calibrated floats. Keeping the model inside its
  competence is worth more than the extra expressiveness.
* The output carries **per-channel sub-scores**, not just a single number. That
  lets the assistant explain *why* two sarees match ("same ikkat pallu, different
  shade"), and makes the ranking auditable rather than a black box.
* Filters are opt-in and their descriptions say so explicitly. Over-constraining
  into an empty result set is the classic tool-calling failure mode, so the field
  docs actively discourage setting filters the user did not ask for.

Binary image data never passes through the LLM. The UI deposits the query image in
a `QueryContext`, and the tool reads `image_source="uploaded"` to pick it up. URLs
are fetched inside the tool with the same validation used by the offline
downloader.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, Field

from src import config
from src.data.download import decode_image, fetch_image_bytes
from src.search import Filters, SareeSearcher

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Query context: how image bytes reach the tool without going via the LLM
# --------------------------------------------------------------------------- #


class QueryContext:
    """Holds the image the user most recently supplied, for the current turn."""

    def __init__(self) -> None:
        self.image: Image.Image | None = None
        self.origin: str = ""

    def set(self, image: Image.Image, origin: str) -> None:
        self.image = image
        self.origin = origin

    def clear(self) -> None:
        self.image = None
        self.origin = ""

    @property
    def has_image(self) -> bool:
        return self.image is not None


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


class SareeSearchInput(BaseModel):
    """Find sarees in the ByrappaSilks catalogue that look like a query image."""

    image_source: str = Field(
        default="uploaded",
        description=(
            "Use the literal string 'uploaded' to search with the image the user "
            "has just attached or pasted a link for (this is almost always what "
            "you want). Alternatively pass a direct http(s) URL ending in an image "
            "file, if the user gave you a URL in the conversation that has not "
            "been loaded yet."
        ),
    )
    top_k: int = Field(
        default=config.DEFAULT_TOP_K,
        ge=1,
        le=config.MAX_TOP_K,
        description="How many similar sarees to return. Default 8.",
    )
    emphasis: Literal["balanced", "colour", "pattern", "fabric"] = Field(
        default="balanced",
        description=(
            "Which visual axis to weight most heavily. "
            "'balanced' for a general 'find similar' request. "
            "'colour' when the user cares about matching the shade. "
            "'pattern' when they want the same print, design, border or pallu work "
            "(also use this when they want the same design in a different colour). "
            "'fabric' when they want the same material, weave or texture."
        ),
    )
    # Optional fields use empty-string / zero sentinels rather than `str | None`.
    # A nullable type serialises to JSON Schema `anyOf: [string, null]`, which
    # several function-calling implementations -- Gemini's schema converter among
    # them -- either reject or silently mishandle. A sentinel keeps the declaration
    # to a single primitive type and is portable across every provider.
    colour_filter: str = Field(
        default="",
        description=(
            "Restrict results to a colour family, e.g. 'red', 'blue', 'cream'. "
            "Only set this when the user explicitly asks for a colour that differs "
            "from the query image. Leave as an empty string for a plain similarity "
            "search."
        ),
    )
    fabric_filter: str = Field(
        default="",
        description=(
            "Restrict results to a fabric, e.g. 'tussar', 'organza', 'linen', "
            "'georgette', 'silk'. Only set when the user explicitly names a fabric. "
            "Leave as an empty string otherwise."
        ),
    )
    max_price: int = Field(
        default=0,
        ge=0,
        description=(
            "Maximum price in INR. Only set when the user states a budget. "
            "Use 0 for no price limit."
        ),
    )
    in_stock_only: bool = Field(
        default=False,
        description=(
            "Return only items currently in stock. Note that most of this "
            "catalogue is out of stock, so only set this when the user explicitly "
            "asks about availability."
        ),
    )


class TextSearchInput(BaseModel):
    """Search the catalogue by description when the user has not given an image."""

    query: str = Field(
        description=(
            "A short natural-language description of the saree the user wants, "
            "e.g. 'purple organza saree with gold zari border'."
        )
    )
    top_k: int = Field(
        default=config.DEFAULT_TOP_K,
        ge=1,
        le=config.MAX_TOP_K,
        description="How many sarees to return. Default 8.",
    )
    colour_filter: str = Field(
        default="", description="Optional colour family filter; empty string for none."
    )
    fabric_filter: str = Field(
        default="", description="Optional fabric filter; empty string for none."
    )
    max_price: int = Field(
        default=0, ge=0, description="Optional maximum price in INR; 0 for no limit."
    )
    in_stock_only: bool = Field(default=False, description="Only return in-stock items.")


class SareeMatchOut(BaseModel):
    """One returned match. Sub-scores are included so matches can be explained."""

    rank: int
    sku: str
    name: str
    score: float = Field(description="Fused similarity, calibrated to 0-1.")
    semantic_score: float = Field(description="Global FashionSigLIP cosine.")
    tile_score: float = Field(description="Fine-grained region (tile) similarity.")
    colour_score: float = Field(description="Masked colour histogram similarity.")
    attribute_score: float = Field(description="Attribute-token agreement.")
    matched_attributes: list[str]
    product_url: str
    retail_price: int
    in_stock: bool


class SareeSearchOutput(BaseModel):
    """Tool return payload."""

    query_summary: str
    weights_used: dict[str, float]
    n_candidates_scored: int
    query_attributes: list[str] = Field(
        default_factory=list,
        description="Attributes the system read off the query image, zero-shot.",
    )
    matches: list[SareeMatchOut] = Field(default_factory=list)
    latency_ms: int = 0
    note: str = ""


# --------------------------------------------------------------------------- #
# Implementations
# --------------------------------------------------------------------------- #


def _to_output(result: Any) -> SareeSearchOutput:
    return SareeSearchOutput(
        query_summary=result.query_summary,
        weights_used=result.weights_used,
        n_candidates_scored=result.n_candidates_scored,
        query_attributes=result.query_attributes,
        latency_ms=result.latency_ms,
        note=result.note,
        matches=[
            SareeMatchOut(
                rank=m.rank,
                sku=m.sku,
                name=m.name,
                score=m.score,
                semantic_score=m.semantic_score,
                tile_score=m.tile_score,
                colour_score=m.colour_score,
                attribute_score=m.attribute_score,
                matched_attributes=m.matched_attributes,
                product_url=m.product_url,
                retail_price=m.retail_price,
                in_stock=m.in_stock,
            )
            for m in result.matches
        ],
    )


@dataclass
class UiSettings:
    """Explicit user-interface controls, which the LLM never sees.

    The LLM chooses *semantic* parameters (which axis to emphasise, whether the
    user asked for a specific colour). The human chooses *presentation* ones (how
    many results, the diversity cap, standing filters). Merging them inside the
    tool keeps a single search path -- an earlier version searched once via the
    tool and then re-searched to apply these, doubling query latency.
    """

    top_k: int = config.DEFAULT_TOP_K
    colour: str | None = None
    fabric: str | None = None
    max_price: int | None = None
    in_stock_only: bool = False
    max_per_sku: int = config.MAX_PER_SKU


class SareeTools:
    """Binds the tool functions to a live searcher and query context."""

    def __init__(
        self,
        searcher: SareeSearcher,
        context: QueryContext,
        ui: UiSettings | None = None,
    ) -> None:
        self.searcher = searcher
        self.context = context
        self.ui = ui or UiSettings()
        self.last_result: Any = None
        self.last_tool_call: dict[str, Any] | None = None

    def _merge(self, args: Any) -> tuple[int, Filters]:
        """Combine LLM-chosen semantics with UI-chosen presentation.

        An explicitly non-default `top_k` from the model wins (the user said "show
        me 12"); otherwise the sidebar value applies. A filter set by the model
        wins over the sidebar, since it came from an explicit request this turn.
        """
        top_k = args.top_k if args.top_k != config.DEFAULT_TOP_K else self.ui.top_k
        return top_k, Filters(
            colour=(args.colour_filter or "").strip() or self.ui.colour,
            fabric=(args.fabric_filter or "").strip() or self.ui.fabric,
            max_price=(args.max_price or 0) or self.ui.max_price,
            in_stock_only=bool(args.in_stock_only) or self.ui.in_stock_only,
        )

    # -- visual similarity ------------------------------------------------ #

    def search_similar_sarees(self, **kwargs: Any) -> dict[str, Any]:
        args = SareeSearchInput(**kwargs)
        self.last_tool_call = {"tool": "search_similar_sarees", "args": args.model_dump()}

        image: Image.Image | None = None
        if args.image_source and args.image_source.lower().startswith("http"):
            try:
                image = decode_image(fetch_image_bytes(args.image_source))
                self.context.set(image, args.image_source)
            except Exception as exc:  # noqa: BLE001 - reported to the LLM as text
                return SareeSearchOutput(
                    query_summary="Could not load the image from that URL.",
                    weights_used={},
                    n_candidates_scored=0,
                    note=f"image_load_failed: {exc}",
                ).model_dump()
        else:
            image = self.context.image

        if image is None:
            return SareeSearchOutput(
                query_summary=(
                    "No image is available yet. Ask the user to upload a saree photo "
                    "or paste a direct image link."
                ),
                weights_used={},
                n_candidates_scored=0,
                note="no_image_available",
            ).model_dump()

        top_k, filters = self._merge(args)
        result = self.searcher.search_by_image(
            image=image,
            top_k=top_k,
            emphasis=args.emphasis,
            filters=filters,
            max_per_sku=self.ui.max_per_sku,
        )
        self.last_result = result
        return _to_output(result).model_dump()

    # -- text search ------------------------------------------------------ #

    def search_catalogue_by_text(self, **kwargs: Any) -> dict[str, Any]:
        args = TextSearchInput(**kwargs)
        self.last_tool_call = {"tool": "search_catalogue_by_text", "args": args.model_dump()}

        top_k, filters = self._merge(args)
        result = self.searcher.search_by_text(
            query=args.query,
            top_k=top_k,
            filters=filters,
            max_per_sku=self.ui.max_per_sku,
        )
        self.last_result = result
        return _to_output(result).model_dump()

    # -- LangChain binding ------------------------------------------------ #

    def as_langchain_tools(self) -> list[Any]:
        """Wrap the two callables as LangChain StructuredTools."""
        from langchain_core.tools import StructuredTool

        return [
            StructuredTool.from_function(
                func=self.search_similar_sarees,
                name="search_similar_sarees",
                description=(
                    "Find sarees in the catalogue that are visually similar to the "
                    "image the user provided. Call this whenever the user has given "
                    "an image (upload or link) and wants similar, matching or "
                    "'more like this' items. Returns ranked matches with similarity "
                    "scores broken down by colour, pattern and fabric."
                ),
                args_schema=SareeSearchInput,
            ),
            StructuredTool.from_function(
                func=self.search_catalogue_by_text,
                name="search_catalogue_by_text",
                description=(
                    "Search the saree catalogue using a text description, for when "
                    "the user has NOT provided an image and instead describes what "
                    "they want (colour, fabric, pattern, budget)."
                ),
                args_schema=TextSearchInput,
            ),
        ]


def catalogue_summary(searcher: SareeSearcher) -> dict[str, Any]:
    """Small factual digest injected into the system prompt.

    Gives the model enough grounding to answer "what fabrics do you have?" without
    a tool call, which is one of the routing behaviours worth getting right.
    """
    meta = searcher.index.metadata
    from collections import Counter

    fabrics = Counter(f for row in meta["fabrics"] for f in row)
    colours = Counter(c for row in meta["colours"] for c in row)
    price = meta["discounted_price"].where(meta["discounted_price"] > 0, meta["retail_price"])
    return {
        "n_images": int(len(meta)),
        "n_designs": int(meta["sku"].nunique()),
        "in_stock": int(meta["in_stock"].sum()),
        "top_fabrics": [f for f, _ in fabrics.most_common(10)],
        "top_colours": [c for c, _ in colours.most_common(10)],
        "price_range_inr": [int(price.min()), int(price.max())],
    }
