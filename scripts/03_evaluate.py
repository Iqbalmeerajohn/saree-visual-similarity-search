"""Stage 3: measure retrieval quality, tune fusion weights, render audit grids.

No manual relevance labelling is required, because the catalogue supplies two
independent, honest sources of ground truth:

Metric 1 - Design-family Recall@k.
    158 SKUs hold 2-11 images which are *the same design in different colourways*
    (verified visually during dataset recon; 143 of them encode the colour
    difference in the product name). Querying with one image of a group and
    checking whether its siblings return measures pattern/design/fabric retrieval
    largely independently of colour. Crucially this metric PENALISES colour
    weighting, so it must never be optimised alone.

Metric 2 - Attribute Precision@k.
    Fraction of the top-k sharing the query's colour / fabric / technique family,
    parsed from product names. This is the deliberate counterweight to Metric 1:
    Colour-P@k rewards exactly what Design-Recall punishes. Optimising the pair
    jointly is what produces a balanced ranking.

Metric 3 - Robustness (self-retrieval@1).
    A reviewer will upload screenshots and phone photos, not catalogue files. Each
    held-out image is perturbed (recompression, downscale, white background,
    brightness/saturation shift, rotation, crop) and we check the original still
    ranks first. This is the metric that justifies the garment-isolation and
    tiling work.

Metric 4 - Visual audit grids, written to eval/grids/ for human inspection.

    python scripts/03_evaluate.py [--tune] [--grids] [--robustness N]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.colour import colour_similarity  # noqa: E402
from src.index import load_index  # noqa: E402
from src.search import Filters, SareeSearcher, SearchWeights  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
for noisy in ("open_clip", "httpx", "httpcore", "urllib3", "huggingface_hub", "PIL"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("eval")

TOP_KS = (1, 5, 10)


# --------------------------------------------------------------------------- #
# Cached per-query component scores
# --------------------------------------------------------------------------- #


@dataclass
class QueryBundle:
    """Component score arrays for one query, so weight sweeps cost nothing."""

    query_pos: int
    candidates: np.ndarray
    semantic: np.ndarray
    tile: np.ndarray
    colour: np.ndarray
    attribute: np.ndarray


def build_bundles(searcher: SareeSearcher, query_positions: list[int]) -> list[QueryBundle]:
    """Precompute all four component scores for each query, using stored vectors."""
    index = searcher.index
    ids = index.metadata["image_id"].to_numpy()
    tokens = [list(t) for t in index.metadata["attr_tokens"]]
    bundles: list[QueryBundle] = []

    for n, pos in enumerate(query_positions, 1):
        gvec = index.global_vectors[pos]
        candidates, semantic = searcher.stage1(
            gvec, Filters(), exclude_image_ids={str(ids[pos])}
        )
        depth = min(config.STAGE1_CANDIDATES, len(candidates))
        candidates, semantic = candidates[:depth], semantic[:depth]

        qtiles = index.tile_vectors[pos].astype(np.float32)
        tile = searcher._tile_scores(qtiles, index.tile_vectors[candidates])
        colour = colour_similarity(index.colour_features[pos], index.colour_features[candidates])

        qtok = set(tokens[pos])
        attribute = np.array(
            [
                len(qtok & set(tokens[c])) / len(qtok | set(tokens[c]))
                if (qtok and tokens[c]) else 0.0
                for c in candidates
            ],
            dtype=np.float32,
        )

        bundles.append(QueryBundle(pos, candidates, semantic, tile, colour, attribute))
        if n % 100 == 0:
            log.info("  bundled %d/%d queries", n, len(query_positions))
    return bundles


def fuse(bundle: QueryBundle, weights: SearchWeights) -> np.ndarray:
    """Weighted fusion of standardised channels — identical to `SareeSearcher`."""
    z = SareeSearcher._standardise
    return (
        weights.semantic * z(bundle.semantic)
        + weights.tile * z(bundle.tile)
        + weights.colour * z(bundle.colour)
        + weights.attribute * z(bundle.attribute)
    )


def rank_with(bundle: QueryBundle, weights: SearchWeights, max_per_sku: int,
               skus: np.ndarray) -> np.ndarray:
    """Return candidate corpus indices in ranked order under `weights`."""
    order = np.argsort(-fuse(bundle, weights))
    if not max_per_sku:
        return bundle.candidates[order]

    seen: dict[str, int] = {}
    kept: list[int] = []
    for position in order:
        idx = int(bundle.candidates[position])
        sku = str(skus[idx])
        if seen.get(sku, 0) >= max_per_sku:
            continue
        seen[sku] = seen.get(sku, 0) + 1
        kept.append(idx)
        if len(kept) >= max(TOP_KS):
            break
    return np.array(kept, dtype=int)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def evaluate(searcher: SareeSearcher, bundles: list[QueryBundle], weights: SearchWeights,
             max_per_sku: int = 0) -> dict[str, float]:
    """Design-family recall + attribute precision under one weight setting.

    `max_per_sku` defaults to 0 (no diversity cap) for metric purposes: capping
    per SKU would mechanically suppress the same-SKU siblings that Metric 1 is
    trying to find, conflating a presentation choice with retrieval quality.
    """
    meta = searcher.index.metadata
    skus = meta["sku"].to_numpy()
    colours = [set(c) for c in meta["colours"]]
    fabrics = [set(f) for f in meta["fabrics"]]
    techniques = [set(t) for t in meta["techniques"]]

    recall = {k: [] for k in TOP_KS}
    rr: list[float] = []
    colour_p, fabric_p, tech_p = [], [], []

    for bundle in bundles:
        ranked = rank_with(bundle, weights, max_per_sku, skus)
        pos = bundle.query_pos
        sibling = skus == skus[pos]
        sibling_hits = [i for i, idx in enumerate(ranked) if sibling[idx]]

        for k in TOP_KS:
            recall[k].append(1.0 if any(i < k for i in sibling_hits) else 0.0)
        rr.append(1.0 / (sibling_hits[0] + 1) if sibling_hits else 0.0)

        top5 = ranked[:5]
        if colours[pos]:
            colour_p.append(np.mean([bool(colours[pos] & colours[i]) for i in top5]))
        if fabrics[pos]:
            fabric_p.append(np.mean([bool(fabrics[pos] & fabrics[i]) for i in top5]))
        if techniques[pos]:
            tech_p.append(np.mean([bool(techniques[pos] & techniques[i]) for i in top5]))

    out = {f"design_recall@{k}": float(np.mean(recall[k])) for k in TOP_KS}
    out["design_mrr"] = float(np.mean(rr))
    out["colour_p@5"] = float(np.mean(colour_p)) if colour_p else 0.0
    out["fabric_p@5"] = float(np.mean(fabric_p)) if fabric_p else 0.0
    out["technique_p@5"] = float(np.mean(tech_p)) if tech_p else 0.0
    # Objective: half the weight on "is this the same kind of saree" (design family
    # and fabric), half on "is it the right colour".
    #
    # An earlier version used a flat mean of the three, which was biased: design
    # recall and fabric precision are both pattern/texture-ish and *design recall
    # actively penalises colour matching*, since same-SKU siblings are the same
    # design in different colourways. A flat mean therefore put 2/3 of the weight
    # on axes that reward ignoring colour, and grid search duly drove the colour
    # weight to 0.07 -- optimising a proxy against the actual product goal, because
    # a shopper who uploads a pink saree does not want the same design in green.
    # Splitting the objective 50/50 between the two axes a shopper cares about
    # removes that bias.
    out["composite"] = float(
        0.5 * np.mean([out["design_recall@10"], out["fabric_p@5"]]) + 0.5 * out["colour_p@5"]
    )
    return out


# The attribute channel is derived from tokens parsed out of product names, and
# Colour-P@5 / Fabric-P@5 are parsed from the *same* names. Turning that channel up
# therefore inflates those two metrics by construction -- it has direct access to
# the ground truth. So it is held at a fixed small value and never tuned, and the
# ablation reports rows with it switched off so the uncontaminated signal is visible.
PINNED_ATTRIBUTE_WEIGHT = 0.08

ABLATIONS: dict[str, dict[str, float]] = {
    "global semantic only": {"semantic": 1.0, "tile": 0.0, "colour": 0.0, "attribute": 0.0},
    "tiles only": {"semantic": 0.0, "tile": 1.0, "colour": 0.0, "attribute": 0.0},
    "colour only": {"semantic": 0.0, "tile": 0.0, "colour": 1.0, "attribute": 0.0},
    "semantic + tiles": {"semantic": 0.6, "tile": 0.4, "colour": 0.0, "attribute": 0.0},
    "semantic + tiles + colour": {"semantic": 0.45, "tile": 0.27, "colour": 0.28,
                                  "attribute": 0.0},
    "all four (hand-set)": {"semantic": 0.40, "tile": 0.24, "colour": 0.28,
                            "attribute": PINNED_ATTRIBUTE_WEIGHT},
}


def random_baselines(searcher: SareeSearcher, bundles: list[QueryBundle]) -> dict[str, float]:
    """Chance-level metrics, so the numbers above can be read as lift and not magic."""
    meta = searcher.index.metadata
    colours = [set(c) for c in meta["colours"]]
    fabrics = [set(f) for f in meta["fabrics"]]
    skus = meta["sku"].to_numpy()
    rng = np.random.default_rng(0)

    recall, colour_p, fabric_p = [], [], []
    for bundle in bundles:
        pos = bundle.query_pos
        pick = rng.choice(len(meta), size=10, replace=False)
        recall.append(1.0 if any(skus[i] == skus[pos] for i in pick) else 0.0)
        if colours[pos]:
            colour_p.append(np.mean([bool(colours[pos] & colours[i]) for i in pick[:5]]))
        if fabrics[pos]:
            fabric_p.append(np.mean([bool(fabrics[pos] & fabrics[i]) for i in pick[:5]]))
    return {
        "design_recall@10": float(np.mean(recall)),
        "colour_p@5": float(np.mean(colour_p)),
        "fabric_p@5": float(np.mean(fabric_p)),
    }


def tune(searcher: SareeSearcher, bundles: list[QueryBundle]) -> tuple[dict[str, float], float]:
    """Grid search over the three visual channels; attribute weight stays pinned.

    See `PINNED_ATTRIBUTE_WEIGHT` for why that channel is excluded from the search.
    """
    best_weights, best_score = None, -1.0
    grid = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.92]
    evaluated = 0
    budget = 1.0 - PINNED_ATTRIBUTE_WEIGHT

    for w_sem in grid:
        for w_tile in grid:
            w_col = budget - w_sem - w_tile
            if w_col < -1e-9 or w_col > budget + 1e-9:
                continue
            weights = SearchWeights(w_sem, w_tile, max(w_col, 0.0), PINNED_ATTRIBUTE_WEIGHT)
            metrics = evaluate(searcher, bundles, weights)
            evaluated += 1
            if metrics["composite"] > best_score:
                best_score, best_weights = metrics["composite"], weights.as_dict()
    log.info("evaluated %d weight combinations", evaluated)
    return best_weights or {}, best_score


# --------------------------------------------------------------------------- #
# Robustness
# --------------------------------------------------------------------------- #


PERTURBATIONS = {
    "jpeg_q55": lambda im: _recompress(im, 55),
    "downscale_384": lambda im: im.resize((384, int(384 * im.height / im.width))),
    "bright_+20%": lambda im: ImageEnhance.Brightness(im).enhance(1.20),
    "saturation_-25%": lambda im: ImageEnhance.Color(im).enhance(0.75),
    "rotate_4deg": lambda im: im.rotate(4, expand=True, fillcolor=(255, 255, 255)),
    "crop_88%": lambda im: im.crop(
        (int(im.width * 0.06), int(im.height * 0.06),
         int(im.width * 0.94), int(im.height * 0.94))
    ),
    "white_background": lambda im: _white_bg(im),
}


def _recompress(image: Image.Image, quality: int) -> Image.Image:
    import io
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def _white_bg(image: Image.Image) -> Image.Image:
    """Replace the estimated backdrop with pure white to simulate a re-shot photo."""
    from src.preprocess import _garment_mask_small, _ANALYSIS_H, _ANALYSIS_W

    array = np.asarray(image.resize((_ANALYSIS_W, _ANALYSIS_H), Image.BILINEAR), np.float32)
    mask = Image.fromarray((_garment_mask_small(array) * 255).astype(np.uint8)).resize(image.size)
    return Image.composite(image, Image.new("RGB", image.size, (255, 255, 255)), mask)


def robustness(searcher: SareeSearcher, n: int, weights: SearchWeights) -> dict[str, float]:
    """Does a perturbed query still retrieve its own catalogue image at rank 1?"""
    meta = searcher.index.metadata
    rng = np.random.default_rng(11)
    positions = rng.choice(len(meta), size=min(n, len(meta)), replace=False)

    hits: dict[str, list[float]] = defaultdict(list)
    for count, pos in enumerate(positions, 1):
        path = config.RAW_IMAGE_DIR / f"{meta.iloc[pos]['image_id']}.webp"
        if not path.exists():
            continue
        with Image.open(path) as raw:
            original = raw.convert("RGB")

        target_id = str(meta.iloc[pos]["image_id"])
        for name, transform in PERTURBATIONS.items():
            try:
                variant = transform(original)
                gvec, tiles, colour, attrs = searcher.features_for_image(variant)
                result = searcher.search_from_features(
                    gvec, tiles, colour, attrs, top_k=5, weights=weights, max_per_sku=0
                )
                got = [m.image_id for m in result.matches]
                hits[name].append(1.0 if got and got[0] == target_id else 0.0)
                hits[name + "@5"].append(1.0 if target_id in got else 0.0)
            except Exception as exc:  # noqa: BLE001
                log.warning("perturbation %s failed on %s: %s", name, target_id, exc)
        if count % 10 == 0:
            log.info("  robustness %d/%d images", count, len(positions))

    summary = {k: float(np.mean(v)) for k, v in hits.items() if v}
    at1 = [v for k, v in summary.items() if not k.endswith("@5")]
    summary["mean_self_retrieval@1"] = float(np.mean(at1)) if at1 else 0.0
    return summary


# --------------------------------------------------------------------------- #
# Visual grids
# --------------------------------------------------------------------------- #


def render_grids(searcher: SareeSearcher, weights: SearchWeights, n_queries: int = 12) -> None:
    """Query + top-5 contact sheets for human inspection."""
    config.GRID_DIR.mkdir(parents=True, exist_ok=True)
    meta = searcher.index.metadata

    # Pick visually diverse queries: spread across dominant colour families.
    chosen: list[int] = []
    for want in ("black", "pink", "green", "blue", "yellow", "white",
                 "maroon", "purple", "orange", "cream", "grey", "gold"):
        for pos in range(len(meta)):
            if pos in chosen:
                continue
            if want in list(meta.iloc[pos]["colours"]):
                chosen.append(pos)
                break
        if len(chosen) >= n_queries:
            break

    tw, th = 200, 300
    for pos in chosen:
        gvec = searcher.index.global_vectors[pos]
        tiles = searcher.index.tile_vectors[pos].astype(np.float32)
        colour = searcher.index.colour_features[pos]
        attrs = list(meta.iloc[pos]["attr_tokens"])
        result = searcher.search_from_features(
            gvec, tiles, colour, attrs, top_k=5, weights=weights,
            exclude_image_ids={str(meta.iloc[pos]["image_id"])},
            max_per_sku=config.MAX_PER_SKU,
        )

        sheet = Image.new("RGB", (tw * 6 + 20, th + 26), "white")
        query_thumb = config.THUMB_DIR / str(meta.iloc[pos]["thumb"])
        if query_thumb.exists():
            sheet.paste(Image.open(query_thumb).convert("RGB").resize((tw, th)), (0, 24))
        for i, match in enumerate(result.matches):
            path = config.THUMB_DIR / match.thumb
            if path.exists():
                sheet.paste(
                    Image.open(path).convert("RGB").resize((tw, th)),
                    (20 + tw * (i + 1), 24),
                )

        from PIL import ImageDraw
        draw = ImageDraw.Draw(sheet)
        draw.text((4, 6), "QUERY", fill=(0, 0, 0))
        for i, match in enumerate(result.matches):
            draw.text((24 + tw * (i + 1), 6), f"#{match.rank}  {match.score:.0%}", fill=(0, 0, 0))

        name = str(meta.iloc[pos]["image_id"])
        sheet.save(config.GRID_DIR / f"query_{name}.png")

    log.info("wrote %d grids to %s", len(chosen), config.GRID_DIR)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def write_report(
    ablation: dict[str, dict[str, float]],
    tuned: dict[str, float] | None,
    robust: dict[str, float] | None,
    n_queries: int,
    calibration: dict[str, float],
) -> None:
    lines = [
        "# Evaluation results",
        "",
        "Generated by `scripts/03_evaluate.py`. No manual relevance labels are used;",
        "ground truth comes from the catalogue's own structure (see the script's",
        "module docstring for the derivation and the caveats).",
        "",
        f"- Queries evaluated: **{n_queries}** (every image belonging to a multi-image SKU)",
        "- Metrics computed without the per-SKU diversity cap, so that presentation",
        "  choices do not contaminate retrieval measurement.",
        "",
        "## Ablation",
        "",
        "`Design R@k` = a sibling of the same design family returned in the top k.",
        "`Colour/Fabric P@5` = share of the top 5 sharing the query's colour/fabric family.",
        "",
        "> Design-recall and Colour-P@5 pull in opposite directions by construction:",
        "> same-SKU siblings are the same design in *different* colours. A configuration",
        "> that maximises design recall alone would be one that ignores colour, which is",
        "> not what a shopper wants. `composite` is the mean of Design R@10, Colour P@5",
        "> and Fabric P@5, and is the objective actually optimised.",
        "",
        "| Configuration | Design R@1 | Design R@5 | Design R@10 | MRR | Colour P@5 | Fabric P@5 | Technique P@5 | Composite |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, metrics in ablation.items():
        lines.append(
            f"| {name} | {metrics['design_recall@1']:.3f} | {metrics['design_recall@5']:.3f} | "
            f"{metrics['design_recall@10']:.3f} | {metrics['design_mrr']:.3f} | "
            f"{metrics['colour_p@5']:.3f} | {metrics['fabric_p@5']:.3f} | "
            f"{metrics['technique_p@5']:.3f} | **{metrics['composite']:.3f}** |"
        )

    if tuned:
        lines += ["", "## Tuned weights", "", "```json", json.dumps(tuned, indent=2), "```"]

    if robust:
        lines += [
            "",
            "## Robustness to query shift",
            "",
            "Each held-out catalogue image is perturbed to imitate a reviewer's",
            "screenshot or phone photo; we then check whether the original still",
            "returns at rank 1. This is the metric that justifies garment isolation,",
            "watermark neutralisation and tiling.",
            "",
            "| Perturbation | self-retrieval@1 | self-retrieval@5 |",
            "|---|---|---|",
        ]
        for name in PERTURBATIONS:
            at1 = robust.get(name)
            at5 = robust.get(name + "@5")
            if at1 is not None:
                lines.append(f"| {name} | {at1:.3f} | {at5 if at5 is None else f'{at5:.3f}'} |")
        lines.append(f"| **mean** | **{robust.get('mean_self_retrieval@1', 0):.3f}** | |")

    lines += [
        "",
        "## Score calibration",
        "",
        "Every item in the corpus is a saree, so raw cosine has a high floor and",
        "reporting it directly would make everything read as ~85% similar. Displayed",
        "scores are rescaled against the corpus's own background similarity, so the",
        "number answers *how similar relative to an arbitrary saree*.",
        "",
        "```json",
        json.dumps(calibration, indent=2),
        "```",
        "",
        "## Visual audit",
        "",
        "See `eval/grids/` for query + top-5 contact sheets.",
        "",
    ]

    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (config.EVAL_DIR / "results.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s", config.EVAL_DIR / "results.md")


def compute_calibration(searcher: SareeSearcher, weights: SearchWeights,
                        bundles: list[QueryBundle]) -> dict[str, float]:
    """Baseline = typical fused score of an arbitrary candidate; ceiling = strong match."""
    all_scores = [fuse(bundle, weights) for bundle in bundles[:250]]
    flat = np.concatenate(all_scores) if all_scores else np.array([0.0, 1.0])
    return {
        "baseline": float(np.percentile(flat, 50)),
        "ceiling": float(np.percentile(flat, 99.9)),
        "p10": float(np.percentile(flat, 10)),
        "p90": float(np.percentile(flat, 90)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="grid search fusion weights")
    parser.add_argument("--grids", action="store_true", help="render visual audit grids")
    parser.add_argument("--robustness", type=int, default=0, help="N images for robustness test")
    args = parser.parse_args()

    searcher = SareeSearcher(load_index())
    meta = searcher.index.metadata
    log.info("index: %d images, %d SKUs", len(meta), meta["sku"].nunique())

    counts = Counter(meta["sku"])
    query_positions = [i for i, sku in enumerate(meta["sku"]) if counts[sku] > 1]
    log.info("design-family queries: %d (from %d multi-image SKUs)",
             len(query_positions), sum(1 for c in counts.values() if c > 1))

    log.info("precomputing component scores…")
    bundles = build_bundles(searcher, query_positions)

    ablation: dict[str, dict[str, float]] = {}
    for name, preset in ABLATIONS.items():
        metrics = evaluate(searcher, bundles, SearchWeights(**preset))
        ablation[name] = metrics
        log.info(
            "%-27s R@10=%.3f colourP=%.3f fabricP=%.3f composite=%.3f",
            name, metrics["design_recall@10"], metrics["colour_p@5"],
            metrics["fabric_p@5"], metrics["composite"],
        )

    chance = random_baselines(searcher, bundles)
    log.info(
        "%-27s R@10=%.3f colourP=%.3f fabricP=%.3f  <- chance",
        "random baseline", chance["design_recall@10"], chance["colour_p@5"],
        chance["fabric_p@5"],
    )

    tuned = None
    best = SearchWeights(**config.WEIGHT_PRESETS["balanced"])
    if args.tune:
        log.info("tuning weights…")
        tuned, score = tune(searcher, bundles)
        log.info("best composite %.4f at %s", score, tuned)
        best = SearchWeights(**tuned)
        ablation["tuned"] = evaluate(searcher, bundles, best)

        # Print the full metric vector for the shipped presets alongside the tuned
        # optimum, so the choice of default is made on evidence and the cost of
        # each emphasis setting is visible rather than asserted.
        log.info("shipped emphasis presets under the same metrics:")
        for name, preset in config.WEIGHT_PRESETS.items():
            metrics = evaluate(searcher, bundles, SearchWeights(**preset))
            ablation[f"preset: {name}"] = metrics
            log.info(
                "  %-9s R@1=%.3f R@10=%.3f colourP=%.3f fabricP=%.3f techP=%.3f composite=%.3f",
                name, metrics["design_recall@1"], metrics["design_recall@10"],
                metrics["colour_p@5"], metrics["fabric_p@5"],
                metrics["technique_p@5"], metrics["composite"],
            )

    # Calibrate with the weights the APP ACTUALLY USES, not the tuned optimum.
    # Calibration maps a fused score onto a displayed 0-1 range, so it is only valid
    # for the weighting that produced it; calibrating against `tuned` while shipping
    # `balanced` would mis-scale every score the user sees.
    shipped = SearchWeights(**config.WEIGHT_PRESETS["balanced"])
    calibration = compute_calibration(searcher, shipped, bundles)
    log.info("calibration (for shipped 'balanced' weights): %s", calibration)

    # Also refresh the live searcher, so grids rendered below show real scores
    # rather than the stale (0, 1) fallback loaded at construction time.
    searcher._calibration = (calibration["baseline"], calibration["ceiling"])

    # Write the constants back into the index's build_info, which is where the app
    # reads them from. Without this the app falls back to (0, 1) and, since the
    # fused score is now a weighted sum of z-scores rather than a cosine, every
    # result clips to 100%.
    info = json.loads(config.BUILD_INFO_PATH.read_text(encoding="utf-8"))
    info["score_calibration"] = calibration
    info["tuned_weights"] = tuned
    info["shipped_weights"] = SearchWeights(**config.WEIGHT_PRESETS["balanced"]).as_dict()
    info["evaluated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    config.BUILD_INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info("wrote calibration into %s", config.BUILD_INFO_PATH)

    robust = robustness(searcher, args.robustness, best) if args.robustness else None
    if robust:
        log.info("mean self-retrieval@1 = %.3f", robust["mean_self_retrieval@1"])

    if args.grids:
        render_grids(searcher, shipped)

    write_report(ablation, tuned, robust, len(query_positions), calibration)

    (config.EVAL_DIR / "metrics.json").write_text(
        json.dumps(
            {"ablation": ablation, "tuned": tuned, "robustness": robust,
             "calibration": calibration, "n_queries": len(query_positions)},
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
