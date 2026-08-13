"""Two-stage visual retrieval: exact recall, then fine-grained reranking.

Pipeline for an image query
---------------------------
1. Preprocess (garment isolation, watermark neutralisation, tiling)  -- preprocess.py
2. Embed global crop + 5 tiles                                       -- embedders.py
3. Stage 1: exact cosine over the fused global vector via FAISS      -- index.py
4. Apply metadata filters, keep the top `STAGE1_CANDIDATES`
5. Stage 2: rerank those candidates on four signals, fused by weight
     semantic  global FashionSigLIP cosine
     tile      Chamfer tile-to-tile similarity (fine-grained regions)
     colour    masked HSV histogram + palette distance
     attribute agreement between zero-shot-predicted query attributes and
               the candidate's attributes parsed from its product name
6. Diversity: cap results per SKU, because 158 SKUs in this catalogue are
   colourway families and an uncapped page fills with near-identical variants
7. Calibrate the fused score into an interpretable 0-1 range

Why rerank at all, rather than just weighting into one vector? Because the tile
and colour comparisons are not inner products over a fixed vector -- the tile
score is a set-to-set match and the colour score is a histogram intersection plus
a palette assignment. Neither can be folded into a single embedding without
losing exactly the fine-grained discrimination they exist to provide.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field

import numpy as np
from PIL import Image

from src import config
from src.colour import colour_features, colour_similarity
from src.data.catalogue import attribute_overlap
from src.embedders import SigLipEncoder, embed_prepared, get_encoder
from src.index import SareeIndex
from src.preprocess import prepare

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Zero-shot attribute vocabulary for query-side tagging
# --------------------------------------------------------------------------- #

_ATTR_PROMPTS: dict[str, dict[str, str]] = {
    "colour": {
        c: f"a {c} coloured saree"
        for c in ("red", "pink", "maroon", "orange", "yellow", "gold", "green",
                  "blue", "purple", "black", "white", "cream", "beige", "brown",
                  "grey", "peach")
    },
    "fabric": {
        f: f"a saree made of {f} fabric"
        for f in ("silk", "tussar", "organza", "cotton", "linen", "georgette",
                  "crepe", "satin", "chiffon", "viscose", "tissue", "pashmina")
    },
    "technique": {
        t: p
        for t, p in {
            "zari": "a saree with a golden zari woven border",
            "floral": "a saree with a floral pattern",
            "print": "a printed saree",
            "embroidery": "a saree with embroidery",
            "checks": "a saree with a checked pattern",
            "stripes": "a saree with striped pattern",
            "ikkat": "an ikkat patterned saree",
            "jaal": "a saree with allover jaal work",
            "plain": "a plain solid colour saree with no pattern",
        }.items()
    },
}


@dataclass
class SearchWeights:
    """Fusion weights. Sum is normalised to 1 on construction."""

    semantic: float = 0.40
    tile: float = 0.24
    colour: float = 0.28
    attribute: float = 0.08

    def __post_init__(self) -> None:
        total = self.semantic + self.tile + self.colour + self.attribute
        if total <= 0:
            raise ValueError("weights must sum to a positive value")
        self.semantic /= total
        self.tile /= total
        self.colour /= total
        self.attribute /= total

    @classmethod
    def from_emphasis(cls, emphasis: str) -> "SearchWeights":
        preset = config.WEIGHT_PRESETS.get(emphasis, config.WEIGHT_PRESETS["balanced"])
        return cls(**preset)

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in asdict(self).items()}


@dataclass
class Filters:
    """Metadata constraints applied between the two retrieval stages."""

    colour: str | None = None
    fabric: str | None = None
    max_price: int | None = None
    in_stock_only: bool = False

    def active(self) -> bool:
        return bool(self.colour or self.fabric or self.max_price or self.in_stock_only)


@dataclass
class Match:
    rank: int
    image_id: str
    sku: str
    name: str
    score: float
    semantic_score: float
    tile_score: float
    colour_score: float
    attribute_score: float
    matched_attributes: list[str]
    image_url: str
    product_url: str
    thumb: str
    retail_price: int
    discounted_price: int
    in_stock: bool


@dataclass
class SearchResult:
    query_summary: str
    weights_used: dict[str, float]
    n_candidates_scored: int
    matches: list[Match] = field(default_factory=list)
    query_attributes: list[str] = field(default_factory=list)
    latency_ms: int = 0
    note: str = ""


class SareeSearcher:
    """Holds the index and answers image and text queries."""

    def __init__(self, index: SareeIndex, encoder: SigLipEncoder | None = None) -> None:
        self.index = index
        self.encoder = encoder or get_encoder()
        self._attr_cache: dict[str, tuple[list[str], np.ndarray]] = {}
        self._calibration = self._load_calibration()
        # Set by the UI's advanced panel to override the emphasis presets. Kept on
        # the searcher rather than threaded through the tool schema, so that the
        # LLM's job stays "pick an emphasis" and the human's manual override is a
        # separate concern.
        self.weight_override: SearchWeights | None = None

    # ------------------------------------------------------------------ #
    # Score calibration
    # ------------------------------------------------------------------ #

    def _load_calibration(self) -> tuple[float, float]:
        """Return (baseline, ceiling) used to map raw fused scores into 0-1.

        Every image in this corpus is a saree, so raw cosine between any two items
        has a high floor. Reporting that directly would render the score
        uninformative -- everything would read as "85% similar". We therefore
        rescale against the corpus's own background similarity, so the displayed
        score answers "how similar is this *relative to an arbitrary saree*".
        """
        info = self.index.build_info.get("score_calibration")
        if isinstance(info, dict) and "baseline" in info and "ceiling" in info:
            return float(info["baseline"]), float(info["ceiling"])
        return 0.0, 1.0

    def _calibrate(self, raw: np.ndarray) -> np.ndarray:
        baseline, ceiling = self._calibration
        if ceiling - baseline < 1e-6:
            return np.clip(raw, 0.0, 1.0)
        return np.clip((raw - baseline) / (ceiling - baseline), 0.0, 1.0)

    # ------------------------------------------------------------------ #
    # Zero-shot query attribute tagging
    # ------------------------------------------------------------------ #

    def _attr_matrix(self, group: str) -> tuple[list[str], np.ndarray]:
        """Embed (once) the prompt set for one attribute group."""
        if group not in self._attr_cache:
            labels = list(_ATTR_PROMPTS[group])
            prompts = [_ATTR_PROMPTS[group][label] for label in labels]
            self._attr_cache[group] = (labels, self.encoder.encode_text(prompts))
        return self._attr_cache[group]

    def predict_attributes(self, global_vec: np.ndarray) -> list[str]:
        """Zero-shot tag a query image with colour / fabric / technique labels.

        Uses the model's own text tower, so no extra model is needed. Only the
        top label per group is taken, and only when it leads the runner-up: a
        confidently-wrong tag would be worse than no tag, since the attribute
        term feeds the rerank.
        """
        if not self.encoder.text_available:
            return []

        predicted: list[str] = []
        for group in _ATTR_PROMPTS:
            try:
                labels, matrix = self._attr_matrix(group)
            except Exception as exc:  # noqa: BLE001
                log.warning("attribute tagging unavailable for %s: %s", group, exc)
                return predicted
            sims = matrix @ global_vec
            order = np.argsort(-sims)
            best, second = order[0], order[1]
            if float(sims[best] - sims[second]) > 0.004:
                predicted.append(labels[best])
        return predicted

    # ------------------------------------------------------------------ #
    # Filtering
    # ------------------------------------------------------------------ #

    def _filter_mask(self, filters: Filters) -> np.ndarray:
        meta = self.index.metadata
        mask = np.ones(len(meta), dtype=bool)
        if filters.colour:
            want = filters.colour.strip().lower()
            mask &= meta["colours"].map(lambda cs: want in list(cs)).to_numpy()
        if filters.fabric:
            want = filters.fabric.strip().lower()
            mask &= meta["fabrics"].map(lambda fs: want in list(fs)).to_numpy()
        if filters.max_price:
            price = meta["discounted_price"].where(
                meta["discounted_price"] > 0, meta["retail_price"]
            )
            mask &= (price <= filters.max_price).to_numpy()
        if filters.in_stock_only:
            mask &= meta["in_stock"].to_numpy()
        return mask

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #

    @staticmethod
    def _tile_scores(query_tiles: np.ndarray, corpus_tiles: np.ndarray) -> np.ndarray:
        """Chamfer similarity between two tile sets, per candidate.

        For each query tile take its best-matching candidate tile, then average
        over query tiles. Mean-of-max rather than a single global max: a lone
        strong tile pair is often a coincidence (two plain mid-body regions),
        whereas agreement across regions is what actually indicates the same
        design. Averaging keeps the border/pallu evidence without letting one
        accidental match dominate.
        """
        if corpus_tiles.size == 0:
            return np.zeros(len(corpus_tiles), dtype=np.float32)
        # (N, T_c, D) x (T_q, D) -> (N, T_c, T_q)
        sims = np.einsum("ntd,qd->ntq", corpus_tiles.astype(np.float32), query_tiles)
        return sims.max(axis=1).mean(axis=1).astype(np.float32)

    @staticmethod
    def _standardise(scores: np.ndarray) -> np.ndarray:
        """Z-score a channel within the candidate set, so weights mean what they say.

        This is load-bearing, not cosmetic. Measured within-query standard
        deviations differ by an order of magnitude across the four channels:

            semantic 0.017 | tile 0.019 | colour 0.085 | attribute 0.178

        Fusing raw scores as `sum(w_i * s_i)` therefore gives a channel influence
        proportional to `w_i * std_i`, not to `w_i`. With the intended "balanced"
        weights that worked out to semantic 14%, colour 48%, attribute 29% -- so
        the nominal 0.40 on the global embedding was actually contributing least,
        and `emphasis="pattern"` ranked *more* by colour than `emphasis="colour"`
        did, because the attribute channel carries colour tokens and had the widest
        spread of all. Standardising first makes the weights honest and the
        `emphasis` enum behave as its documentation claims.

        Z-score rather than min-max because a single outlying candidate would
        otherwise compress the rest of the range.
        """
        std = float(scores.std())
        if std < 1e-8:              # a constant channel carries no ranking signal
            return np.zeros_like(scores)
        return ((scores - scores.mean()) / std).astype(np.float32)

    def _rerank(
        self,
        candidates: np.ndarray,
        semantic: np.ndarray,
        query_tiles: np.ndarray,
        query_colour: np.ndarray,
        query_attrs: list[str],
        weights: SearchWeights,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        tile = self._tile_scores(query_tiles, self.index.tile_vectors[candidates])
        colour = colour_similarity(query_colour, self.index.colour_features[candidates])

        if query_attrs:
            meta = self.index.metadata.iloc[candidates]
            attribute = np.array(
                [attribute_overlap(query_attrs, list(tokens)) for tokens in meta["attr_tokens"]],
                dtype=np.float32,
            )
        else:
            attribute = np.zeros(len(candidates), dtype=np.float32)

        # Fuse standardised channels; report the raw values, which are what a human
        # can actually interpret on a result card.
        fused = (
            weights.semantic * self._standardise(semantic)
            + weights.tile * self._standardise(tile)
            + weights.colour * self._standardise(colour)
            + weights.attribute * self._standardise(attribute)
        )
        return fused.astype(np.float32), {
            "semantic": semantic,
            "tile": tile,
            "colour": colour,
            "attribute": attribute,
        }

    # ------------------------------------------------------------------ #
    # Result assembly
    # ------------------------------------------------------------------ #

    def _assemble(
        self,
        candidates: np.ndarray,
        fused: np.ndarray,
        parts: dict[str, np.ndarray],
        top_k: int,
        max_per_sku: int,
        query_attrs: list[str],
    ) -> list[Match]:
        display = self._calibrate(fused)
        order = np.argsort(-fused)

        matches: list[Match] = []
        per_sku: dict[str, int] = {}
        for position in order:
            if len(matches) >= top_k:
                break
            row_idx = int(candidates[position])
            row = self.index.metadata.iloc[row_idx]
            sku = str(row["sku"])
            if max_per_sku and per_sku.get(sku, 0) >= max_per_sku:
                continue
            per_sku[sku] = per_sku.get(sku, 0) + 1

            tokens = list(row["attr_tokens"])
            shared = [t for t in tokens if t in set(query_attrs)] if query_attrs else []

            matches.append(
                Match(
                    rank=len(matches) + 1,
                    image_id=str(row["image_id"]),
                    sku=sku,
                    name=str(row["name"]),
                    score=round(float(display[position]), 4),
                    semantic_score=round(float(parts["semantic"][position]), 4),
                    tile_score=round(float(parts["tile"][position]), 4),
                    colour_score=round(float(parts["colour"][position]), 4),
                    attribute_score=round(float(parts["attribute"][position]), 4),
                    matched_attributes=shared or tokens[:4],
                    image_url=str(row["image_url"]),
                    product_url=str(row["product_url"]),
                    thumb=str(row["thumb"]),
                    retail_price=int(row["retail_price"]),
                    discounted_price=int(row["discounted_price"]),
                    in_stock=bool(row["in_stock"]),
                )
            )
        return matches

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def stage1(
        self,
        global_vec: np.ndarray,
        filters: Filters,
        exclude_image_ids: set[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact recall + metadata filtering. Returns (candidate_idx, semantic).

        Scans the whole corpus rather than a truncated top-k. At ~1k vectors that
        is sub-millisecond, and doing it exhaustively means a metadata filter can
        never push a relevant item outside a pre-truncated candidate list.
        """
        scores, indices = self.index.search(global_vec, len(self.index))
        keep = self._filter_mask(filters)[indices]
        if exclude_image_ids:
            ids = self.index.metadata["image_id"].to_numpy()
            keep &= ~np.isin(ids[indices], list(exclude_image_ids))
        return indices[keep], scores[keep]

    def search_from_features(
        self,
        global_vec: np.ndarray,
        tile_vecs: np.ndarray,
        query_colour: np.ndarray,
        query_attrs: list[str],
        top_k: int = config.DEFAULT_TOP_K,
        weights: SearchWeights | None = None,
        filters: Filters | None = None,
        max_per_sku: int = config.MAX_PER_SKU,
        exclude_image_ids: set[str] | None = None,
    ) -> SearchResult:
        """Rank the corpus given already-computed query features.

        Split out from `search_by_image` so that evaluation and weight tuning can
        reuse the index's own stored vectors as queries, making a full sweep over
        hundreds of queries a pure-NumPy operation with no re-embedding.
        """
        started = time.time()
        filters = filters or Filters()
        weights = weights or SearchWeights()
        top_k = max(1, min(int(top_k), config.MAX_TOP_K))

        indices, scores = self.stage1(global_vec, filters, exclude_image_ids)
        if len(indices) == 0:
            return SearchResult(
                query_summary="No catalogue items matched the requested filters.",
                weights_used=weights.as_dict(),
                n_candidates_scored=0,
                query_attributes=query_attrs,
                note="filters_excluded_everything",
            )

        depth = min(config.STAGE1_CANDIDATES, len(indices))
        candidates, semantic = indices[:depth], scores[:depth]
        fused, parts = self._rerank(
            candidates, semantic, tile_vecs, query_colour, query_attrs, weights
        )
        matches = self._assemble(candidates, fused, parts, top_k, max_per_sku, query_attrs)

        return SearchResult(
            query_summary="Visually similar sarees",
            weights_used=weights.as_dict(),
            n_candidates_scored=int(depth),
            matches=matches,
            query_attributes=query_attrs,
            latency_ms=int((time.time() - started) * 1000),
        )

    def features_for_image(
        self, image: Image.Image
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Full query-side feature extraction: the shared path with index building."""
        prepared = prepare(image)
        global_vec, tile_vecs = embed_prepared(prepared, self.encoder)
        query_colour = colour_features(prepared.garment, prepared.mask)
        return global_vec, tile_vecs, query_colour, self.predict_attributes(global_vec)

    def search_by_image(
        self,
        image: Image.Image,
        top_k: int = config.DEFAULT_TOP_K,
        emphasis: str = "balanced",
        filters: Filters | None = None,
        max_per_sku: int = config.MAX_PER_SKU,
        exclude_image_ids: set[str] | None = None,
    ) -> SearchResult:
        """Find visually similar sarees for a query image."""
        started = time.time()
        filters = filters or Filters()
        weights = self.weight_override or SearchWeights.from_emphasis(emphasis)
        top_k = max(1, min(int(top_k), config.MAX_TOP_K))

        global_vec, tile_vecs, query_colour, query_attrs = self.features_for_image(image)

        indices, scores = self.stage1(global_vec, filters, exclude_image_ids)

        note = ""
        if len(indices) == 0:
            return SearchResult(
                query_summary="No catalogue items matched the requested filters.",
                weights_used=weights.as_dict(),
                n_candidates_scored=0,
                query_attributes=query_attrs,
                latency_ms=int((time.time() - started) * 1000),
                note="filters_excluded_everything",
            )

        depth = min(config.STAGE1_CANDIDATES, len(indices))
        candidates, semantic = indices[:depth], scores[:depth]

        fused, parts = self._rerank(
            candidates, semantic, tile_vecs, query_colour, query_attrs, weights
        )
        matches = self._assemble(candidates, fused, parts, top_k, max_per_sku, query_attrs)

        summary = "Visually similar sarees"
        if query_attrs:
            summary += f" to a query reading as: {', '.join(query_attrs)}"
        if filters.active():
            bits = [
                f"colour={filters.colour}" if filters.colour else "",
                f"fabric={filters.fabric}" if filters.fabric else "",
                f"max_price={filters.max_price}" if filters.max_price else "",
                "in_stock" if filters.in_stock_only else "",
            ]
            summary += " | filters: " + ", ".join(b for b in bits if b)

        return SearchResult(
            query_summary=summary,
            weights_used=weights.as_dict(),
            n_candidates_scored=int(depth),
            matches=matches,
            query_attributes=query_attrs,
            latency_ms=int((time.time() - started) * 1000),
            note=note,
        )

    def search_by_text(
        self,
        query: str,
        top_k: int = config.DEFAULT_TOP_K,
        filters: Filters | None = None,
        max_per_sku: int = config.MAX_PER_SKU,
    ) -> SearchResult:
        """Attribute/text search using the shared image-text embedding space."""
        started = time.time()
        filters = filters or Filters()
        top_k = max(1, min(int(top_k), config.MAX_TOP_K))

        if not self.encoder.text_available:
            return SearchResult(
                query_summary="Text search is unavailable in this deployment.",
                weights_used={},
                n_candidates_scored=0,
                note="text_tower_unavailable",
            )

        text_vec = self.encoder.encode_text([query])[0]
        scores, indices = self.index.search(text_vec, len(self.index))

        mask = self._filter_mask(filters)
        keep = mask[indices]
        indices, scores = indices[keep], scores[keep]
        if len(indices) == 0:
            return SearchResult(
                query_summary=f"Nothing matched '{query}' with those filters.",
                weights_used={},
                n_candidates_scored=0,
                note="filters_excluded_everything",
            )

        # Text-image cosine lives on a different scale from image-image cosine, so
        # it is min-max scaled across the retrieved set purely for display.
        span = float(scores.max() - scores.min())
        display = (scores - scores.min()) / span if span > 1e-6 else np.ones_like(scores)

        matches: list[Match] = []
        per_sku: dict[str, int] = {}
        for position, row_idx in enumerate(indices):
            if len(matches) >= top_k:
                break
            row = self.index.metadata.iloc[int(row_idx)]
            sku = str(row["sku"])
            if max_per_sku and per_sku.get(sku, 0) >= max_per_sku:
                continue
            per_sku[sku] = per_sku.get(sku, 0) + 1
            matches.append(
                Match(
                    rank=len(matches) + 1,
                    image_id=str(row["image_id"]),
                    sku=sku,
                    name=str(row["name"]),
                    score=round(float(display[position]), 4),
                    semantic_score=round(float(scores[position]), 4),
                    tile_score=0.0,
                    colour_score=0.0,
                    attribute_score=0.0,
                    matched_attributes=list(row["attr_tokens"])[:4],
                    image_url=str(row["image_url"]),
                    product_url=str(row["product_url"]),
                    thumb=str(row["thumb"]),
                    retail_price=int(row["retail_price"]),
                    discounted_price=int(row["discounted_price"]),
                    in_stock=bool(row["in_stock"]),
                )
            )

        return SearchResult(
            query_summary=f"Catalogue text search for '{query}'",
            weights_used={"text": 1.0},
            n_candidates_scored=int(len(indices)),
            matches=matches,
            latency_ms=int((time.time() - started) * 1000),
        )

    def get_catalogue_image(self, image_id: str) -> Image.Image | None:
        """Load a committed thumbnail, used by the 'more like this' flow."""
        row = self.index.metadata[self.index.metadata["image_id"] == image_id]
        if row.empty:
            return None
        path = config.THUMB_DIR / str(row.iloc[0]["thumb"])
        if not path.exists():
            return None
        return Image.open(path).convert("RGB")
