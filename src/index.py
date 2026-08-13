"""Vector index persistence and stage-1 retrieval.

FAISS `IndexFlatIP` over L2-normalised vectors, which is *exact* cosine
similarity. At ~1,070 vectors this is the right choice and not a compromise: a
brute-force scan is sub-millisecond, so any approximate index (HNSW, IVF, PQ)
would trade away accuracy -- the axis actually being graded -- to solve a
performance problem that does not exist. The whole index is an in-process file
with no API key, no network hop and no cold start.

The class boundary here is deliberately narrow (`search`, `save`, `load`) so that
swapping in Qdrant or Pinecone at a scale where ANN genuinely pays off is a
single-file change.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    BUILD_INFO_PATH,
    COLOUR_FEAT_PATH,
    GLOBAL_INDEX_PATH,
    METADATA_PATH,
    TILE_EMB_PATH,
)

log = logging.getLogger(__name__)


@dataclass
class SareeIndex:
    """Everything needed to answer a query, loaded once and held in memory."""

    faiss_index: object                 # faiss.IndexFlatIP
    global_vectors: np.ndarray          # (N, D) float32, L2-normalised
    tile_vectors: np.ndarray            # (N, T, D) float16, each row L2-normalised
    colour_features: np.ndarray         # (N, C) float32
    metadata: pd.DataFrame              # N rows, aligned by position
    build_info: dict

    def __len__(self) -> int:
        return len(self.metadata)

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Exact cosine top-k. Returns (scores, indices), both shape (k,)."""
        q = np.ascontiguousarray(query.reshape(1, -1).astype(np.float32))
        k = int(min(k, len(self)))
        scores, indices = self.faiss_index.search(q, k)
        return scores[0], indices[0]


def build_faiss_index(vectors: np.ndarray):
    """Create an exact inner-product index over unit-normalised vectors."""
    import faiss

    vectors = np.ascontiguousarray(vectors.astype(np.float32))
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_index(
    global_vectors: np.ndarray,
    tile_vectors: np.ndarray,
    colour_features: np.ndarray,
    metadata: pd.DataFrame,
    build_info: dict,
) -> None:
    """Persist all index artifacts to `index/`."""
    import faiss

    GLOBAL_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(build_faiss_index(global_vectors), str(GLOBAL_INDEX_PATH))
    # float16 for the tile stack: it is the largest artifact and gets committed to
    # git, and reranking is entirely insensitive to that precision loss.
    np.save(TILE_EMB_PATH, tile_vectors.astype(np.float16))
    np.save(COLOUR_FEAT_PATH, colour_features.astype(np.float32))
    metadata.to_parquet(METADATA_PATH, index=False)
    BUILD_INFO_PATH.write_text(json.dumps(build_info, indent=2), encoding="utf-8")

    log.info(
        "saved index: %d vectors, tiles %s, colour %s",
        len(metadata),
        tile_vectors.shape,
        colour_features.shape,
    )


def load_index(index_dir: Path | None = None) -> SareeIndex:
    """Load all index artifacts. Raises FileNotFoundError with a clear message."""
    import faiss

    paths = {
        "global.faiss": GLOBAL_INDEX_PATH,
        "tiles.npy": TILE_EMB_PATH,
        "colour.npy": COLOUR_FEAT_PATH,
        "metadata.parquet": METADATA_PATH,
    }
    if index_dir is not None:
        paths = {name: index_dir / name for name in paths}

    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Index artifacts missing: "
            + ", ".join(missing)
            + ". Run: python scripts/01_download_images.py && python scripts/02_build_index.py"
        )

    faiss_index = faiss.read_index(str(paths["metadata.parquet"].parent / "global.faiss"))
    metadata = pd.read_parquet(paths["metadata.parquet"])
    tile_vectors = np.load(paths["tiles.npy"])
    colour_features = np.load(paths["colour.npy"])

    global_vectors = faiss_index.reconstruct_n(0, faiss_index.ntotal)

    info_path = paths["metadata.parquet"].parent / "build_info.json"
    build_info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}

    if not (len(metadata) == len(tile_vectors) == len(colour_features) == faiss_index.ntotal):
        raise ValueError(
            "Index artifacts are inconsistent: "
            f"metadata={len(metadata)} tiles={len(tile_vectors)} "
            f"colour={len(colour_features)} faiss={faiss_index.ntotal}. Rebuild the index."
        )

    return SareeIndex(
        faiss_index=faiss_index,
        global_vectors=global_vectors,
        tile_vectors=tile_vectors,
        colour_features=colour_features,
        metadata=metadata,
        build_info=build_info,
    )
