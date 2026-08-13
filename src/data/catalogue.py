"""Catalogue loading and attribute extraction from the product feed.

The dataset ships as a CSV of remote image URLs with a single free-text `Name`
column. That column is unusually informative -- it reliably encodes fabric,
colour, decorative technique and regional style -- so parsing it with a fixed
vocabulary gives structured metadata for filtering, reranking and evaluation
without any model inference.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import CSV_PATH

# --------------------------------------------------------------------------- #
# Attribute vocabularies
#
# Order matters: multi-word entries are matched first so that "off white" wins
# over "white" and "semi silk" over "silk". Values are canonical families, keys
# are surface forms observed in the feed.
# --------------------------------------------------------------------------- #

COLOUR_VOCAB: dict[str, str] = {
    "off white": "white", "half white": "white", "royal blue": "blue",
    "navy blue": "blue", "navy": "blue", "sky blue": "blue", "rani pink": "pink",
    "baby pink": "pink", "light pink": "pink", "dark pink": "pink",
    "pastel mint green": "green", "mint green": "green", "olive green": "green",
    "mehendi": "green", "bottle green": "green", "parrot green": "green",
    "coffe brown": "brown", "coffee brown": "brown", "chocolate": "brown",
    "deep maroon": "maroon", "wine": "maroon", "rust": "orange",
    "mustard": "yellow", "golden": "gold", "silver": "grey", "gray": "grey",
    "off-white": "white", "ivory": "white", "beige": "beige", "cream": "cream",
    "peach": "peach", "lavender": "purple", "violet": "purple",
    "magenta": "pink", "turquoise": "blue", "teal": "blue", "aqua": "blue",
    "pink": "pink", "white": "white", "black": "black", "green": "green",
    "blue": "blue", "yellow": "yellow", "purple": "purple", "red": "red",
    "orange": "orange", "gold": "gold", "grey": "grey", "brown": "brown",
    "maroon": "maroon", "multicolour": "multicolour", "multi colour": "multicolour",
}

FABRIC_VOCAB: dict[str, str] = {
    "semi silk": "semi silk", "pure silk": "silk", "mysore silk": "silk",
    "raw silk": "silk", "munga silk": "munga", "tussar silk": "tussar",
    "viscose silk": "viscose", "russian viscose": "viscose",
    "organza tissue": "organza", "tissue": "tissue", "tussar": "tussar",
    "organza": "organza", "georgette": "georgette", "chiffon": "chiffon",
    "crape": "crepe", "crepe": "crepe", "satin": "satin", "linen": "linen",
    "cotton": "cotton", "pashmina": "pashmina", "munga": "munga",
    "viscose": "viscose", "modal": "modal", "jute": "jute", "net": "net",
    "silk": "silk",
}

TECHNIQUE_VOCAB: dict[str, str] = {
    "block print": "block print", "digital print": "digital print",
    "temple border": "temple border", "zari": "zari", "floral": "floral",
    "printed": "print", "print": "print", "embroidery": "embroidery",
    "embroidered": "embroidery", "aplic": "applique", "applic": "applique",
    "applique": "applique", "handloom": "handloom", "jaal": "jaal",
    "jaal work": "jaal", "buta": "buta", "butta": "buta", "booti": "buta",
    "checks": "checks", "check": "checks", "stripes": "stripes",
    "striped": "stripes", "ikkat": "ikkat", "ikat": "ikkat",
    "bandhani": "bandhani", "batik": "batik", "kalamkari": "kalamkari",
    "jacquard": "jacquard", "woven": "woven", "sequin": "sequin",
    "mirror": "mirror", "kasuti": "kasuti", "stone work": "stone work",
}

REGION_VOCAB: dict[str, str] = {
    "banarasi": "banarasi", "banaras": "banarasi", "mysore": "mysore",
    "kanchi": "kanjivaram", "kanjivaram": "kanjivaram", "chanderi": "chanderi",
    "maheshwari": "maheshwari", "bhagalpur": "bhagalpuri",
    "bhagalpuri": "bhagalpuri", "dharmavaram": "dharmavaram", "ilkal": "ilkal",
    "molkalmuru": "molkalmuru", "gadwal": "gadwal", "uppada": "uppada",
    "paithani": "paithani", "patola": "patola", "sambalpuri": "sambalpuri",
}

SKU_RE = re.compile(r"\b[A-Z]{2}\d{5,7}\b")


@dataclass(frozen=True)
class Attributes:
    """Structured attributes parsed out of a product name."""

    colours: tuple[str, ...] = field(default=())
    fabrics: tuple[str, ...] = field(default=())
    techniques: tuple[str, ...] = field(default=())
    regions: tuple[str, ...] = field(default=())

    def as_tokens(self) -> tuple[str, ...]:
        return self.colours + self.fabrics + self.techniques + self.regions


def _match_vocab(text: str, vocab: dict[str, str]) -> tuple[str, ...]:
    """Return canonical families present in `text`, longest surface form first.

    Matched spans are blanked out so that a longer phrase consumes its substrings
    ("off white" prevents a second, spurious "white" match).
    """
    found: list[str] = []
    working = text
    for surface in sorted(vocab, key=len, reverse=True):
        pattern = r"\b" + re.escape(surface) + r"\b"
        if re.search(pattern, working):
            canonical = vocab[surface]
            if canonical not in found:
                found.append(canonical)
            working = re.sub(pattern, " ", working)
    return tuple(found)


def parse_attributes(name: str) -> Attributes:
    """Extract fabric / colour / technique / region families from a product name."""
    text = SKU_RE.sub(" ", str(name)).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return Attributes(
        colours=_match_vocab(text, COLOUR_VOCAB),
        fabrics=_match_vocab(text, FABRIC_VOCAB),
        techniques=_match_vocab(text, TECHNIQUE_VOCAB),
        regions=_match_vocab(text, REGION_VOCAB),
    )


def _to_int(value: object) -> int:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return 0


def load_catalogue(csv_path: Path | str = CSV_PATH) -> pd.DataFrame:
    """Load and clean the product feed.

    Returns one row per image URL (the feed's natural grain) with parsed
    attribute columns appended. `SKU` is deliberately *not* treated as a primary
    key: 158 SKUs carry 2-11 rows which are colourway variants of one design.
    """
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]

    df = df.rename(
        columns={
            "Name": "name",
            "SKU": "sku",
            "Stock": "stock",
            "Retail Price": "retail_price",
            "Discounted Price": "discounted_price",
            "image_url": "image_url",
            "Website Link": "product_url",
        }
    )

    df["name"] = df["name"].astype(str).str.strip()
    df["sku"] = df["sku"].astype(str).str.strip()
    df["image_url"] = df["image_url"].astype(str).str.strip()
    df["product_url"] = df["product_url"].astype(str).str.strip()

    df = df[df["image_url"].str.startswith("http")].copy()
    df = df.drop_duplicates(subset=["image_url"]).reset_index(drop=True)

    df["stock"] = df["stock"].map(_to_int).clip(lower=0)   # feed contains a -1
    df["retail_price"] = df["retail_price"].map(_to_int)
    df["discounted_price"] = df["discounted_price"].map(_to_int)
    df["in_stock"] = df["stock"] > 0

    parsed = df["name"].map(parse_attributes)
    df["colours"] = [list(a.colours) for a in parsed]
    df["fabrics"] = [list(a.fabrics) for a in parsed]
    df["techniques"] = [list(a.techniques) for a in parsed]
    df["regions"] = [list(a.regions) for a in parsed]
    df["attr_tokens"] = [list(a.as_tokens()) for a in parsed]

    df["image_id"] = [f"{i:05d}" for i in range(len(df))]
    return df


def attribute_overlap(a: list[str] | tuple[str, ...], b: list[str] | tuple[str, ...]) -> float:
    """Jaccard overlap between two attribute-token sets, used as a rerank bonus."""
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
