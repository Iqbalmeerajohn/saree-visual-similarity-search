"""Shared image preprocessing for both index building and query time.

This module is deliberately the *only* place image geometry is decided. The
indexed images are studio shots on a light backdrop; a reviewer's query may be a
screenshot or a phone photo. Running identical code on both sides is what keeps
the two distributions comparable -- query/index skew is the dominant real-world
failure mode for this kind of retrieval.

Each transform here is motivated by a measured property of the dataset (see
README "Dataset discovery"):

1. Watermark neutralisation -- a BYRAPPASILKS mark sits top-left on much of the
   corpus and is absent from user queries, creating a systematic domain shift.
2. Garment-region isolation -- ~22% of images are shot on styled sets with vases,
   arches and decorative panels. Left in, a global embedding partly ranks on props.
3. Tiling -- the median image is 935x1399, so a single 224px resize is a ~6x
   downsample that destroys the zari border and weave detail that actually
   distinguishes one saree from another.

Segmentation approach and why it is not a simple threshold
----------------------------------------------------------
A naive "pixel differs from background colour" mask fails twice on this corpus,
and both failures were observed during development:

* White, cream and pastel sarees -- the single largest colour group in the feed --
  are close in RGB to the light studio backdrop, so their interiors were being
  classified as background, punching holes in the mask and biasing the colour
  histogram away from exactly those items.
* Styled sets contain props and two-tone backdrops which a threshold happily
  includes in the garment box.

So instead: flood-fill the background inward from the frame border (interior
light pixels are unreachable and therefore stay garment), then keep only the
connected component containing the frame centre (props and backdrop panels are
not connected to the centred garment, so they drop out).

Only NumPy and Pillow are used -- no OpenCV or scikit-learn -- which keeps the
deployment image small and the build fast.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from src.config import MAX_QUERY_SIDE, TILES, WATERMARK_FRAC

# Analysis resolution for segmentation. Small on purpose: the mask only needs to
# be accurate to ~1% of frame width, and this keeps the whole chain a few ms.
_ANALYSIS_W, _ANALYSIS_H = 160, 240

# Per-pixel mean absolute channel distance (0-255) within which a pixel is a
# *candidate* background pixel. Only candidates reachable from the border become
# actual background.
_BG_TOLERANCE = 22.0

# Max flood-fill / component-growth iterations. Each propagates one pixel; the
# diagonal of the analysis grid bounds what is ever needed.
_GROW_ITERS = 300

_BBOX_PAD = 0.035
_MIN_BOX_W, _MIN_BOX_H = 0.30, 0.42
_FALLBACK_BOX = (0.09, 0.02, 0.91, 0.99)


@dataclass(frozen=True)
class Prepared:
    """Everything the embedders and colour descriptor need from one image."""

    garment: Image.Image                # global garment crop
    tiles: tuple[Image.Image, ...]      # fixed-layout crops of `garment`
    mask: np.ndarray                    # bool, (_ANALYSIS_H, _ANALYSIS_W), garment=True
    bbox: tuple[int, int, int, int]     # crop box in the source frame


# --------------------------------------------------------------------------- #
# Basic geometry
# --------------------------------------------------------------------------- #


def downscale(image: Image.Image, max_side: int = MAX_QUERY_SIDE) -> Image.Image:
    """Cap the longest side. Query images arrive at arbitrary resolution."""
    longest = max(image.size)
    if longest <= max_side:
        return image
    scale = max_side / longest
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.LANCZOS)


def background_colour(array: np.ndarray) -> np.ndarray:
    """Median colour of a thin border ring.

    The median rather than the mean keeps this robust to props intruding on the
    frame edge, which happens on the styled-set images, provided they occupy
    under half of the ring.
    """
    h, w, _ = array.shape
    bh, bw = max(1, int(h * 0.04)), max(1, int(w * 0.04))
    ring = np.concatenate(
        [
            array[:bh].reshape(-1, 3),
            array[-bh:].reshape(-1, 3),
            array[:, :bw].reshape(-1, 3),
            array[:, -bw:].reshape(-1, 3),
        ]
    )
    return np.median(ring, axis=0)


def neutralise_watermark(image: Image.Image, fill: tuple[int, int, int]) -> Image.Image:
    """Overwrite the top-left watermark patch with a flat background colour.

    Filling with the *estimated background colour* rather than with neighbouring
    pixels is deliberate: it guarantees the patch is classified as background by
    the segmentation below. An earlier version pasted a donor crop, which left a
    faint block that the mask then picked up as garment.
    """
    w, h = image.size
    ww, wh = int(w * WATERMARK_FRAC[0]), int(h * WATERMARK_FRAC[1])
    if ww < 2 or wh < 2:
        return image
    out = image.copy()
    out.paste(Image.new("RGB", (ww, wh), fill), (0, 0))
    return out


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #


def _grow(seed: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """4-connected region growth of `seed` constrained to `allowed`.

    Vectorised as iterative binary dilation, which is far faster than a Python
    BFS at this grid size and converges in well under `_GROW_ITERS` in practice
    because the regions involved are large and blob-like.
    """
    region = seed & allowed
    if not region.any():
        return region
    for _ in range(_GROW_ITERS):
        grown = region.copy()
        grown[1:, :] |= region[:-1, :]
        grown[:-1, :] |= region[1:, :]
        grown[:, 1:] |= region[:, :-1]
        grown[:, :-1] |= region[:, 1:]
        grown &= allowed
        if grown.sum() == region.sum():
            break
        region = grown
    return region


def _garment_mask_small(array: np.ndarray) -> np.ndarray:
    """Garment mask on the analysis grid. See module docstring for the method."""
    h, w, _ = array.shape
    bg = background_colour(array)
    candidate_bg = np.abs(array - bg).sum(axis=2) / 3.0 <= _BG_TOLERANCE

    # 1. Flood-fill background inward from the border. Interior light-coloured
    #    fabric is unreachable and therefore survives as garment.
    border = np.zeros((h, w), dtype=bool)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    background = _grow(border, candidate_bg)

    foreground = ~background

    # 2. Keep only the component containing the frame centre. Props, podiums and
    #    two-tone backdrop panels are not connected to the centred garment.
    seed = np.zeros((h, w), dtype=bool)
    seed[int(h * 0.34) : int(h * 0.66), int(w * 0.42) : int(w * 0.58)] = True
    garment = _grow(seed & foreground, foreground)

    if garment.mean() < 0.06:
        # Centre seed missed (unusual composition). Fall back to all foreground,
        # then to a centred ellipse if that is degenerate too.
        garment = foreground
    if garment.mean() < 0.06:
        ys, xs = np.mgrid[0:h, 0:w]
        cy, cx = h / 2, w / 2
        garment = ((xs - cx) / (cx * 0.8)) ** 2 + ((ys - cy) / (cy * 0.9)) ** 2 < 1.0
    return garment


def _bbox_from_mask(mask: np.ndarray) -> tuple[float, float, float, float]:
    """Fractional bounding box of a mask, padded, with a plausibility guard."""
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return _FALLBACK_BOX

    h, w = mask.shape
    x0, x1 = cols[0] / w, (cols[-1] + 1) / w
    y0, y1 = rows[0] / h, (rows[-1] + 1) / h

    if (x1 - x0) < _MIN_BOX_W or (y1 - y0) < _MIN_BOX_H:
        return _FALLBACK_BOX

    return (
        max(0.0, x0 - _BBOX_PAD),
        max(0.0, y0 - _BBOX_PAD),
        min(1.0, x1 + _BBOX_PAD),
        min(1.0, y1 + _BBOX_PAD),
    )


def tile_crops(garment: Image.Image) -> tuple[Image.Image, ...]:
    """Fixed-layout tiles over the garment crop.

    A fixed layout rather than detected regions is a deliberate trade-off: the
    corpus composition is highly consistent -- garment centred, vertical, filling
    67-99% of frame width -- so fixed fractions land on comparable garment parts
    across images, at zero inference cost and with no failure mode of their own.
    """
    w, h = garment.size
    crops = []
    for x0, y0, x1, y1 in TILES:
        box = (
            int(x0 * w),
            int(y0 * h),
            max(int(x1 * w), int(x0 * w) + 2),
            max(int(y1 * h), int(y0 * h) + 2),
        )
        crops.append(garment.crop(box))
    return tuple(crops)


def prepare(image: Image.Image) -> Prepared:
    """Full preprocessing chain. The single entry point used by every caller."""
    image = downscale(image.convert("RGB"))

    probe = np.asarray(
        image.resize((_ANALYSIS_W, _ANALYSIS_H), Image.BILINEAR), dtype=np.float32
    )
    bg = background_colour(probe)
    clean = neutralise_watermark(image, tuple(int(c) for c in bg))  # type: ignore[arg-type]

    array = np.asarray(
        clean.resize((_ANALYSIS_W, _ANALYSIS_H), Image.BILINEAR), dtype=np.float32
    )
    frame_mask = _garment_mask_small(array)

    x0f, y0f, x1f, y1f = _bbox_from_mask(frame_mask)
    w, h = clean.size
    bbox = (int(x0f * w), int(y0f * h), int(x1f * w), int(y1f * h))

    garment = clean.crop(bbox)
    if garment.width < 16 or garment.height < 16:      # pathological input
        garment, bbox = clean, (0, 0, w, h)

    # Re-derive the mask on the crop so it aligns with the colour descriptor's
    # sampling grid rather than with the original frame.
    crop_array = np.asarray(
        garment.resize((_ANALYSIS_W, _ANALYSIS_H), Image.BILINEAR), dtype=np.float32
    )
    mask = _garment_mask_small(crop_array)

    return Prepared(garment=garment, tiles=tile_crops(garment), mask=mask, bbox=bbox)
