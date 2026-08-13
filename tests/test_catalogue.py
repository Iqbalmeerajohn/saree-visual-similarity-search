"""Attribute parsing from product names."""

from __future__ import annotations

from src.data.catalogue import attribute_overlap, load_catalogue, parse_attributes


def test_multiword_surface_forms_win_over_substrings() -> None:
    """'off white' must not also register a bare 'white', and 'royal blue' -> blue."""
    attrs = parse_attributes("Pashmina - Banarasi Saree - Half white Colour QS209227")
    assert attrs.colours == ("white",)
    assert "banarasi" in attrs.regions

    attrs = parse_attributes("Russian Viscose Saree Royal Blue with Golden Zari Elephant QS243136")
    assert attrs.colours == ("blue",) or set(attrs.colours) == {"blue", "gold"}
    assert "viscose" in attrs.fabrics
    assert "zari" in attrs.techniques


def test_sku_codes_are_stripped_before_matching() -> None:
    """A SKU like AA313403 must not contribute spurious letters to the match."""
    attrs = parse_attributes("Munga Crape Sarees - Blue Colour AA313403")
    assert attrs.colours == ("blue",)
    assert "crepe" in attrs.fabrics


def test_colour_families_are_canonicalised() -> None:
    assert parse_attributes("Linen Saree Deep Maroon AA213084").colours == ("maroon",)
    assert parse_attributes("Saree Rani Pink Colour").colours == ("pink",)
    assert parse_attributes("Pure Mysore Silk Coffe Brown With Gold Zari").colours[0] == "brown"


def test_empty_and_garbage_names_do_not_raise() -> None:
    for name in ("", "   ", "12345", "!!!", "nan"):
        attrs = parse_attributes(name)
        assert attrs.as_tokens() == () or isinstance(attrs.as_tokens(), tuple)


def test_attribute_overlap_is_jaccard() -> None:
    assert attribute_overlap(["a", "b"], ["a", "b"]) == 1.0
    assert attribute_overlap(["a"], ["b"]) == 0.0
    assert attribute_overlap([], ["a"]) == 0.0
    assert abs(attribute_overlap(["a", "b"], ["b", "c"]) - 1 / 3) < 1e-9


def test_catalogue_loads_with_expected_shape() -> None:
    """Guards the dataset facts the README and evaluation depend on."""
    df = load_catalogue()
    assert len(df) == 1074, "feed row count changed"
    assert df["image_url"].is_unique
    assert df["sku"].nunique() == 655, "SKU count changed"
    assert (df["stock"] >= 0).all(), "the feed contains a -1 stock value that must be clipped"
    assert df["image_id"].is_unique
    for column in ("colours", "fabrics", "techniques", "regions", "attr_tokens"):
        assert column in df.columns


def test_multi_image_skus_are_colourway_families() -> None:
    """The premise behind the evaluation's ground truth.

    158 SKUs carry multiple images, and in the large majority the product names
    differ (by colour word), confirming these are colour variants of one design
    rather than repeat shots of one product.
    """
    df = load_catalogue()
    groups = df.groupby("sku")["name"].nunique()
    sizes = df.groupby("sku").size()
    multi = sizes[sizes > 1].index
    assert len(multi) == 158
    differing = int((groups[multi] > 1).sum())
    assert differing >= 140, f"only {differing} multi-image SKUs have differing names"
