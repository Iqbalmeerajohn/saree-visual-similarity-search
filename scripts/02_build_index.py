"""Stage 2: preprocess, embed and index every downloaded catalogue image.

Writes to `index/`:
    global.faiss       exact-cosine index over fused global vectors
    tiles.npy          per-image tile embeddings, for the rerank stage
    colour.npy         masked HSV histogram + palette descriptors
    metadata.parquet   product metadata + parsed attributes, aligned by position
    thumbs/            256px thumbnails, committed so the app never hot-links
    build_info.json    provenance of the artifacts above

    python scripts/02_build_index.py [--limit N]

Resumable: partial embedding progress is checkpointed to index/.cache_*.npy so an
interrupted run (this machine is memory-constrained) resumes instead of restarting.
"""

from __future__ import annotations

import argparse
import gc
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.colour import colour_features  # noqa: E402
from src.data.catalogue import load_catalogue  # noqa: E402
from src.embedders import embed_prepared, get_encoder  # noqa: E402
from src.index import save_index  # noqa: E402
from src.preprocess import prepare  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
for noisy in ("open_clip", "httpx", "httpcore", "urllib3", "huggingface_hub", "filelock", "PIL"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("build")

CHECKPOINT_EVERY = 50


def _checkpoint_paths() -> tuple[Path, Path, Path, Path]:
    d = config.INDEX_DIR
    return (
        d / ".cache_global.npy",
        d / ".cache_tiles.npy",
        d / ".cache_colour.npy",
        d / ".cache_done.npy",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="process only the first N images")
    parser.add_argument("--fresh", action="store_true", help="ignore checkpoints")
    args = parser.parse_args()

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    config.THUMB_DIR.mkdir(parents=True, exist_ok=True)

    catalogue = load_catalogue()

    # Keep only rows whose image actually downloaded.
    catalogue["local_path"] = [
        str(config.RAW_IMAGE_DIR / f"{image_id}.webp") for image_id in catalogue["image_id"]
    ]
    exists = catalogue["local_path"].map(lambda p: Path(p).exists())
    dropped = int((~exists).sum())
    catalogue = catalogue[exists].reset_index(drop=True)
    if args.limit:
        catalogue = catalogue.head(args.limit).reset_index(drop=True)

    n = len(catalogue)
    log.info("indexing %d images (%d feed rows had no downloadable image)", n, dropped)

    g_path, t_path, c_path, d_path = _checkpoint_paths()
    encoder = get_encoder()
    dim, n_tiles = encoder.dim, config.N_TILES

    if not args.fresh and all(p.exists() for p in (g_path, t_path, c_path, d_path)):
        globals_ = np.load(g_path)
        tiles = np.load(t_path)
        colours = np.load(c_path)
        done = np.load(d_path)
        if len(done) != n:
            log.warning("checkpoint size mismatch, starting fresh")
            globals_, tiles, colours, done = None, None, None, None  # type: ignore[assignment]
    else:
        globals_, tiles, colours, done = None, None, None, None  # type: ignore[assignment]

    if globals_ is None:
        globals_ = np.zeros((n, dim), np.float32)
        tiles = np.zeros((n, n_tiles, dim), np.float32)
        colours = np.zeros((n, config.COLOUR_FEAT_DIM), np.float32)
        done = np.zeros(n, bool)
    else:
        log.info("resuming: %d/%d already embedded", int(done.sum()), n)

    started = time.time()
    processed = 0
    for i, row in catalogue.iterrows():
        thumb_path = config.THUMB_DIR / f"{row['image_id']}.webp"
        if done[i] and thumb_path.exists():
            continue
        try:
            with Image.open(row["local_path"]) as raw:
                image = raw.convert("RGB")

            prepared = prepare(image)
            global_vec, tile_vecs = embed_prepared(prepared, encoder)
            globals_[i] = global_vec
            tiles[i] = tile_vecs
            colours[i] = colour_features(prepared.garment, prepared.mask)

            if not thumb_path.exists():
                thumb = prepared.garment.copy()
                thumb.thumbnail((config.THUMB_SIZE, config.THUMB_SIZE), Image.LANCZOS)
                thumb.save(thumb_path, "WEBP", quality=88)

            done[i] = True
            processed += 1
        except Exception as exc:  # noqa: BLE001 - one bad image must not fail the build
            log.warning("skipping %s: %s", row["image_id"], exc)

        if processed and processed % CHECKPOINT_EVERY == 0:
            np.save(g_path, globals_)
            np.save(t_path, tiles)
            np.save(c_path, colours)
            np.save(d_path, done)
            gc.collect()
            rate = processed / (time.time() - started)
            remaining = (n - int(done.sum())) / max(rate, 1e-6)
            log.info(
                "%d/%d embedded (%.2f img/s, ~%.0f min left)",
                int(done.sum()), n, rate, remaining / 60,
            )

    np.save(g_path, globals_)
    np.save(t_path, tiles)
    np.save(c_path, colours)
    np.save(d_path, done)

    keep = np.where(done)[0]
    log.info("embedded %d/%d images", len(keep), n)
    if len(keep) == 0:
        raise SystemExit("nothing embedded; aborting")

    metadata = catalogue.iloc[keep].reset_index(drop=True)
    metadata["thumb"] = [f"{i}.webp" for i in metadata["image_id"]]
    metadata = metadata.drop(columns=["local_path"])

    build_info = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_images": int(len(keep)),
        "n_designs_sku": int(metadata["sku"].nunique()),
        "feed_rows": int(len(load_catalogue())),
        "embedding_model": config.SIGLIP_HF_REPO,
        "embed_dim": dim,
        "n_tiles": n_tiles,
        "tile_layout": [list(t) for t in config.TILES],
        "colour_feature_dim": config.COLOUR_FEAT_DIM,
        "hsv_bins": list(config.HSV_BINS),
        "palette_k": config.PALETTE_K,
        "weight_presets": config.WEIGHT_PRESETS,
        "vector_store": "faiss.IndexFlatIP (exact cosine)",
    }

    save_index(globals_[keep], tiles[keep], colours[keep], metadata, build_info)

    for path in (g_path, t_path, c_path, d_path):
        path.unlink(missing_ok=True)

    log.info("done in %.1f min", (time.time() - started) / 60)


if __name__ == "__main__":
    main()
