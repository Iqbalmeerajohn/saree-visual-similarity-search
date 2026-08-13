"""Explicit colour descriptor, computed over the garment mask only.

Why an explicit colour feature at all, when we already have a strong neural
embedding? Two reasons, both grounded in this dataset:

1. Vision-language encoders are trained toward semantic invariance and
   systematically under-weight exact hue -- yet colour is the first thing a human
   judges when asked "is this saree similar?".
2. The catalogue contains 158 SKUs that are the *same design in different
   colourways*. Colour is therefore a genuinely independent axis here, not a
   redundant one, and it needs its own controllable weight.

Masking is the detail that makes it work: computed over the whole frame, every
item shot on the same grey studio backdrop would score as colour-similar.

Pure NumPy + Pillow, no OpenCV or scikit-learn.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.config import HSV_BINS, PALETTE_K

_PALETTE_PIXELS = 2000       # subsample budget for k-means
_KMEANS_ITERS = 12
_RNG_SEED = 0


def _masked_pixels(crop: Image.Image, mask: np.ndarray) -> np.ndarray:
    """Return garment RGB pixels as an (N, 3) float array in 0-1."""
    small = crop.resize((mask.shape[1], mask.shape[0]), Image.BILINEAR)
    rgb = np.asarray(small, dtype=np.float32) / 255.0
    pixels = rgb[mask]
    if pixels.size == 0:                       # mask degenerated
        pixels = rgb.reshape(-1, 3)
    return pixels


def _rgb_to_hsv(pixels: np.ndarray) -> np.ndarray:
    """Vectorised RGB->HSV for an (N, 3) array in 0-1. Returns H,S,V in 0-1."""
    r, g, b = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    maxc = pixels.max(axis=1)
    minc = pixels.min(axis=1)
    span = maxc - minc

    value = maxc
    saturation = np.where(maxc > 1e-6, span / np.maximum(maxc, 1e-6), 0.0)

    hue = np.zeros_like(maxc)
    nz = span > 1e-6
    rc = np.where(nz, (maxc - r) / np.maximum(span, 1e-6), 0.0)
    gc = np.where(nz, (maxc - g) / np.maximum(span, 1e-6), 0.0)
    bc = np.where(nz, (maxc - b) / np.maximum(span, 1e-6), 0.0)

    hue = np.where(nz & (maxc == r), (bc - gc) % 6.0, hue)
    hue = np.where(nz & (maxc == g) & (maxc != r), 2.0 + rc - bc, hue)
    hue = np.where(nz & (maxc == b) & (maxc != r) & (maxc != g), 4.0 + gc - rc, hue)
    hue = (hue / 6.0) % 1.0

    return np.stack([hue, saturation, value], axis=1)


def hsv_histogram(hsv: np.ndarray) -> np.ndarray:
    """L1-normalised joint HSV histogram, flattened."""
    hb, sb, vb = HSV_BINS
    hi = np.clip((hsv[:, 0] * hb).astype(np.int32), 0, hb - 1)
    si = np.clip((hsv[:, 1] * sb).astype(np.int32), 0, sb - 1)
    vi = np.clip((hsv[:, 2] * vb).astype(np.int32), 0, vb - 1)
    flat = (hi * sb + si) * vb + vi
    hist = np.bincount(flat, minlength=hb * sb * vb).astype(np.float32)
    total = hist.sum()
    return hist / total if total > 0 else hist


def _kmeans(pixels: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Minimal k-means++ style palette extraction. Returns (centres, weights)."""
    rng = np.random.default_rng(_RNG_SEED)
    if len(pixels) > _PALETTE_PIXELS:
        pixels = pixels[rng.choice(len(pixels), _PALETTE_PIXELS, replace=False)]
    k = min(k, len(pixels))
    if k == 0:
        return np.zeros((PALETTE_K, 3), np.float32), np.zeros(PALETTE_K, np.float32)

    # Spread initial centres by picking the farthest point from those chosen.
    centres = [pixels[rng.integers(len(pixels))]]
    for _ in range(k - 1):
        d = np.min(
            np.stack([np.sum((pixels - c) ** 2, axis=1) for c in centres]), axis=0
        )
        centres.append(pixels[int(np.argmax(d))])
    centres = np.stack(centres)

    labels = np.zeros(len(pixels), dtype=np.int32)
    for _ in range(_KMEANS_ITERS):
        dist = ((pixels[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        new_labels = dist.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            members = pixels[labels == j]
            if len(members):
                centres[j] = members.mean(axis=0)

    weights = np.bincount(labels, minlength=k).astype(np.float32)
    weights /= max(weights.sum(), 1e-6)

    order = np.argsort(-weights)
    centres, weights = centres[order], weights[order]

    if k < PALETTE_K:                                  # pad to fixed width
        centres = np.vstack([centres, np.zeros((PALETTE_K - k, 3), np.float32)])
        weights = np.concatenate([weights, np.zeros(PALETTE_K - k, np.float32)])
    return centres.astype(np.float32), weights.astype(np.float32)


def colour_features(crop: Image.Image, mask: np.ndarray) -> np.ndarray:
    """Concatenated [HSV histogram | palette centres + weights] descriptor.

    Fixed width `config.COLOUR_FEAT_DIM` so the whole corpus stacks into one array.
    """
    pixels = _masked_pixels(crop, mask)
    hist = hsv_histogram(_rgb_to_hsv(pixels))
    centres, weights = _kmeans(pixels, PALETTE_K)
    palette = np.concatenate([centres.reshape(-1), weights])
    return np.concatenate([hist, palette]).astype(np.float32)


def _split(feature: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_hist = HSV_BINS[0] * HSV_BINS[1] * HSV_BINS[2]
    hist = feature[:n_hist]
    rest = feature[n_hist:]
    centres = rest[: PALETTE_K * 3].reshape(PALETTE_K, 3)
    weights = rest[PALETTE_K * 3 :]
    return hist, centres, weights


def colour_similarity(query: np.ndarray, corpus: np.ndarray) -> np.ndarray:
    """Colour similarity in [0, 1] of one query against a stack of descriptors.

    Combines histogram intersection (robust, captures the overall distribution)
    with a weighted palette distance (sharper on the one or two dominant shades
    that drive human judgement). 50/50 -- histogram alone is too forgiving of a
    shifted dominant hue, palette alone too brittle on multi-colour prints.
    """
    if corpus.ndim == 1:
        corpus = corpus[None, :]
    n_hist = HSV_BINS[0] * HSV_BINS[1] * HSV_BINS[2]

    q_hist, q_centres, q_weights = _split(query)
    c_hist = corpus[:, :n_hist]
    intersection = np.minimum(c_hist, q_hist[None, :]).sum(axis=1)

    rest = corpus[:, n_hist:]
    c_centres = rest[:, : PALETTE_K * 3].reshape(-1, PALETTE_K, 3)
    c_weights = rest[:, PALETTE_K * 3 :]

    # Earth-mover-lite: for each query palette entry, distance to its closest
    # corpus entry, weighted by the query entry's share of the garment.
    diff = np.linalg.norm(
        c_centres[:, None, :, :] - q_centres[None, :, None, :], axis=3
    )                                                     # (N, PALETTE_K, PALETTE_K)
    nearest = diff.min(axis=2)                            # (N, PALETTE_K)
    max_dist = np.sqrt(3.0)
    palette_sim = 1.0 - (nearest * q_weights[None, :]).sum(axis=1) / max_dist

    # Penalise corpus items whose own dominant colours are unmatched (asymmetry
    # guard: a mostly-cream saree should not match a cream-bordered red one).
    nearest_rev = diff.min(axis=1)                        # (N, PALETTE_K)
    palette_sim_rev = 1.0 - (nearest_rev * c_weights).sum(axis=1) / max_dist
    palette = 0.5 * (palette_sim + palette_sim_rev)

    return np.clip(0.5 * intersection + 0.5 * palette, 0.0, 1.0).astype(np.float32)
