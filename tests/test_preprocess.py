"""Preprocessing: garment isolation, masking, tiling, degenerate inputs."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.colour import colour_features, colour_similarity
from src.config import COLOUR_FEAT_DIM, N_TILES
from src.preprocess import downscale, prepare


def synthetic_saree(
    bg: tuple[int, int, int] = (216, 216, 216),
    garment: tuple[int, int, int] = (180, 30, 90),
    size: tuple[int, int] = (600, 900),
    prop: bool = False,
) -> Image.Image:
    """A centred garment-like blob on a flat backdrop, optionally with a side prop."""
    image = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(image)
    w, h = size
    draw.polygon(
        [(w * 0.42, h * 0.06), (w * 0.58, h * 0.06),
         (w * 0.76, h * 0.95), (w * 0.24, h * 0.95)],
        fill=garment,
    )
    if prop:
        # A vase-like object at the far left, separated from the garment by backdrop.
        draw.ellipse([w * 0.02, h * 0.70, w * 0.14, h * 0.96], fill=(90, 70, 50))
    return image


def test_prepare_returns_consistent_structure() -> None:
    prepared = prepare(synthetic_saree())
    assert len(prepared.tiles) == N_TILES
    assert prepared.mask.dtype == bool
    assert prepared.garment.mode == "RGB"
    assert prepared.garment.width > 0 and prepared.garment.height > 0
    for tile in prepared.tiles:
        assert tile.width >= 2 and tile.height >= 2


def test_garment_box_is_centred_on_the_garment() -> None:
    image = synthetic_saree()
    prepared = prepare(image)
    x0, _, x1, _ = prepared.bbox
    centre = (x0 + x1) / 2 / image.width
    assert 0.35 < centre < 0.65, f"box centre at {centre:.2f} of width"
    assert (x1 - x0) / image.width > 0.4


def test_side_prop_is_excluded_from_the_garment_box() -> None:
    """The largest-component step must drop objects not connected to the centre."""
    with_prop = prepare(synthetic_saree(prop=True))
    without = prepare(synthetic_saree(prop=False))
    assert with_prop.bbox[0] >= without.bbox[0] - 12, (
        f"prop pulled the box left: {with_prop.bbox} vs {without.bbox}"
    )


def test_light_garment_interior_is_not_masked_away() -> None:
    """The failure this design exists to prevent.

    A near-white garment on a light backdrop must still yield a substantial mask;
    a naive colour-distance threshold punched holes through exactly these items,
    and white/cream is the largest colour group in the catalogue.
    """
    prepared = prepare(synthetic_saree(bg=(232, 232, 232), garment=(246, 244, 240)))
    assert prepared.mask.mean() > 0.15, f"mask collapsed to {prepared.mask.mean():.3f}"


def test_mask_covers_a_plausible_share_of_the_crop() -> None:
    prepared = prepare(synthetic_saree())
    assert 0.2 < prepared.mask.mean() < 0.95


@pytest.mark.parametrize(
    "size", [(8, 8), (1, 400), (400, 1), (20, 3000), (4000, 30)]
)
def test_pathological_sizes_do_not_raise(size: tuple[int, int]) -> None:
    prepared = prepare(Image.new("RGB", size, (200, 200, 200)))
    assert len(prepared.tiles) == N_TILES


def test_uniform_image_falls_back_gracefully() -> None:
    """No garment at all: must not crash and must not return an empty mask."""
    prepared = prepare(Image.new("RGB", (500, 700), (128, 128, 128)))
    assert prepared.mask.mean() > 0.0
    assert len(prepared.tiles) == N_TILES


def test_prepare_is_deterministic() -> None:
    image = synthetic_saree()
    first, second = prepare(image), prepare(image)
    assert first.bbox == second.bbox
    assert np.array_equal(first.mask, second.mask)


def test_downscale_caps_longest_side_and_preserves_aspect() -> None:
    out = downscale(Image.new("RGB", (3000, 4500)), max_side=1024)
    assert max(out.size) == 1024
    assert abs(out.width / out.height - 3000 / 4500) < 0.01
    small = Image.new("RGB", (100, 150))
    assert downscale(small, 1024).size == (100, 150)


def test_colour_features_have_fixed_width_and_discriminate_hue() -> None:
    red = prepare(synthetic_saree(garment=(200, 20, 20)))
    green = prepare(synthetic_saree(garment=(20, 200, 20)))
    red_feat = colour_features(red.garment, red.mask)
    green_feat = colour_features(green.garment, green.mask)

    assert red_feat.shape == (COLOUR_FEAT_DIM,)
    assert green_feat.shape == (COLOUR_FEAT_DIM,)

    same = float(colour_similarity(red_feat, red_feat[None, :])[0])
    different = float(colour_similarity(red_feat, green_feat[None, :])[0])
    assert same > 0.95, f"self-similarity only {same:.3f}"
    assert different < 0.6, f"red vs green scored {different:.3f}"
    assert same > different


def test_colour_similarity_accepts_a_stack() -> None:
    prepared = prepare(synthetic_saree())
    feat = colour_features(prepared.garment, prepared.mask)
    stack = np.stack([feat, feat, feat])
    out = colour_similarity(feat, stack)
    assert out.shape == (3,)
    assert np.all(out > 0.95)
