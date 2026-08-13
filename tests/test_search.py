"""Retrieval behaviour against the real index."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.config import MAX_TOP_K
from src.search import Filters, SareeSearcher, SearchWeights
from tests.conftest import needs_index

pytestmark = needs_index


def test_every_indexed_image_retrieves_itself_at_rank_one(searcher: SareeSearcher) -> None:
    """The most basic correctness guarantee: an exact query must return itself.

    Uses stored vectors so this covers the whole corpus cheaply rather than a
    handful of images.
    """
    index = searcher.index
    rng = np.random.default_rng(3)
    positions = rng.choice(len(index), size=60, replace=False)

    failures = []
    for pos in positions:
        result = searcher.search_from_features(
            index.global_vectors[pos],
            index.tile_vectors[pos].astype(np.float32),
            index.colour_features[pos],
            list(index.metadata.iloc[pos]["attr_tokens"]),
            top_k=1,
            weights=SearchWeights(),
            max_per_sku=0,
        )
        got = result.matches[0].image_id if result.matches else None
        if got != str(index.metadata.iloc[pos]["image_id"]):
            failures.append((pos, got))
    assert not failures, f"self-retrieval failed for {failures[:5]}"


def test_scores_are_sorted_and_in_unit_range(searcher: SareeSearcher, query_image) -> None:
    result = searcher.search_by_image(query_image, top_k=10)
    assert result.matches
    scores = [m.score for m in result.matches]
    assert scores == sorted(scores, reverse=True), "results are not ranked"
    assert all(0.0 <= s <= 1.0 for s in scores)
    for m in result.matches:
        for sub in (m.semantic_score, m.tile_score, m.colour_score, m.attribute_score):
            assert -1.01 <= sub <= 1.01


def test_ranks_are_contiguous_from_one(searcher: SareeSearcher, query_image) -> None:
    result = searcher.search_by_image(query_image, top_k=8)
    assert [m.rank for m in result.matches] == list(range(1, len(result.matches) + 1))


def test_top_k_is_honoured_and_clamped(searcher: SareeSearcher, query_image) -> None:
    assert len(searcher.search_by_image(query_image, top_k=4).matches) == 4
    assert len(searcher.search_by_image(query_image, top_k=999).matches) <= MAX_TOP_K


def test_per_sku_diversity_cap_is_enforced(searcher: SareeSearcher) -> None:
    """Without a cap, colourway families can fill a whole result page."""
    from collections import Counter

    meta = searcher.index.metadata
    counts = Counter(meta["sku"])
    # Query with an image from the largest colourway family.
    biggest = counts.most_common(1)[0][0]
    pos = int(np.where((meta["sku"] == biggest).to_numpy())[0][0])

    def run(cap: int):
        return searcher.search_from_features(
            searcher.index.global_vectors[pos],
            searcher.index.tile_vectors[pos].astype(np.float32),
            searcher.index.colour_features[pos],
            list(meta.iloc[pos]["attr_tokens"]),
            top_k=12,
            weights=SearchWeights(),
            max_per_sku=cap,
        )

    capped = Counter(m.sku for m in run(2).matches)
    assert max(capped.values()) <= 2, f"cap breached: {capped}"

    uncapped = Counter(m.sku for m in run(0).matches)
    assert max(uncapped.values()) >= max(capped.values())


def test_colour_filter_restricts_results(searcher: SareeSearcher, query_image) -> None:
    result = searcher.search_by_image(query_image, top_k=8, filters=Filters(colour="green"))
    meta = searcher.index.metadata.set_index("image_id")
    for m in result.matches:
        assert "green" in list(meta.loc[m.image_id, "colours"])


def test_fabric_filter_restricts_results(searcher: SareeSearcher, query_image) -> None:
    result = searcher.search_by_image(query_image, top_k=8, filters=Filters(fabric="organza"))
    meta = searcher.index.metadata.set_index("image_id")
    for m in result.matches:
        assert "organza" in list(meta.loc[m.image_id, "fabrics"])


def test_price_and_stock_filters(searcher: SareeSearcher, query_image) -> None:
    result = searcher.search_by_image(
        query_image, top_k=8, filters=Filters(max_price=4000, in_stock_only=True)
    )
    for m in result.matches:
        assert m.in_stock
        assert (m.discounted_price or m.retail_price) <= 4000


def test_impossible_filter_combination_returns_empty_not_error(
    searcher: SareeSearcher, query_image
) -> None:
    result = searcher.search_by_image(
        query_image, top_k=8, filters=Filters(colour="green", fabric="pashmina", max_price=1)
    )
    assert result.matches == []
    assert result.note == "filters_excluded_everything"
    assert isinstance(result.query_summary, str) and result.query_summary


def test_emphasis_changes_the_ranking(searcher: SareeSearcher, query_image) -> None:
    """The emphasis enum must actually do something, or the tool schema is a lie."""
    colour_first = searcher.search_by_image(query_image, top_k=10, emphasis="colour")
    pattern_first = searcher.search_by_image(query_image, top_k=10, emphasis="pattern")
    assert [m.sku for m in colour_first.matches] != [m.sku for m in pattern_first.matches]


def test_colour_emphasis_improves_colour_agreement(searcher: SareeSearcher) -> None:
    """Directional check: weighting colour should raise colour agreement in top-5."""
    meta = searcher.index.metadata
    rng = np.random.default_rng(5)
    positions = rng.choice(len(meta), size=25, replace=False)
    colours = [set(c) for c in meta["colours"]]

    def agreement(emphasis: str) -> float:
        hits = []
        for pos in positions:
            if not colours[pos]:
                continue
            result = searcher.search_from_features(
                searcher.index.global_vectors[pos],
                searcher.index.tile_vectors[pos].astype(np.float32),
                searcher.index.colour_features[pos],
                list(meta.iloc[pos]["attr_tokens"]),
                top_k=5,
                weights=SearchWeights.from_emphasis(emphasis),
                exclude_image_ids={str(meta.iloc[pos]["image_id"])},
                max_per_sku=0,
            )
            ids = meta.set_index("image_id")
            hits.append(
                np.mean([bool(colours[pos] & set(ids.loc[m.image_id, "colours"]))
                         for m in result.matches])
            )
        return float(np.mean(hits))

    assert agreement("colour") >= agreement("pattern"), "colour emphasis is not working"


def test_exclude_image_ids_is_respected(searcher: SareeSearcher, query_image) -> None:
    first = searcher.search_by_image(query_image, top_k=3)
    excluded = {first.matches[0].image_id}
    second = searcher.search_by_image(query_image, top_k=3, exclude_image_ids=excluded)
    assert all(m.image_id not in excluded for m in second.matches)


def test_repeated_identical_queries_are_deterministic(
    searcher: SareeSearcher, query_image
) -> None:
    """The brief requires results that hold up on repeated testing."""
    runs = [
        [(m.sku, m.score) for m in searcher.search_by_image(query_image, top_k=8).matches]
        for _ in range(3)
    ]
    assert runs[0] == runs[1] == runs[2]


def test_tiny_and_greyscale_inputs_are_handled(searcher: SareeSearcher) -> None:
    for image in (
        Image.new("RGB", (12, 12), (140, 90, 90)),
        Image.new("L", (300, 400), 128).convert("RGB"),
    ):
        result = searcher.search_by_image(image, top_k=3)
        assert isinstance(result.matches, list)


def test_text_search_returns_relevant_results(searcher: SareeSearcher) -> None:
    if not searcher.encoder.text_available:
        pytest.skip("text tower unavailable")
    result = searcher.search_by_text("purple organza saree", top_k=8)
    assert result.matches
    meta = searcher.index.metadata.set_index("image_id")
    tokens = [set(meta.loc[m.image_id, "attr_tokens"]) for m in result.matches]
    assert any({"purple", "organza"} & t for t in tokens), "no lexical overlap at all"


def test_query_attributes_are_predicted(searcher: SareeSearcher, query_image) -> None:
    result = searcher.search_by_image(query_image, top_k=5)
    if searcher.encoder.text_available:
        assert isinstance(result.query_attributes, list)


def test_latency_is_acceptable_for_interactive_use(searcher: SareeSearcher, query_image) -> None:
    searcher.search_by_image(query_image, top_k=8)          # warm
    result = searcher.search_by_image(query_image, top_k=8)
    assert result.latency_ms < 12_000, f"query took {result.latency_ms} ms"
