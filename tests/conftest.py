"""Shared fixtures. Index-dependent tests skip cleanly when artifacts are absent."""

from __future__ import annotations

import pytest

from src.config import GLOBAL_INDEX_PATH, METADATA_PATH


def _index_ready() -> bool:
    return GLOBAL_INDEX_PATH.exists() and METADATA_PATH.exists()


needs_index = pytest.mark.skipif(
    not _index_ready(),
    reason="index artifacts missing; run scripts/01_download_images.py then 02_build_index.py",
)


@pytest.fixture(scope="session")
def searcher():
    """One searcher for the whole session: loading the model costs ~35s."""
    if not _index_ready():
        pytest.skip("index artifacts missing")
    from src.index import load_index
    from src.search import SareeSearcher

    return SareeSearcher(load_index())


@pytest.fixture(scope="session")
def query_image(searcher):
    """A real catalogue image to use as a query."""
    image_id = str(searcher.index.metadata.iloc[0]["image_id"])
    image = searcher.get_catalogue_image(image_id)
    if image is None:
        pytest.skip("thumbnails missing")
    return image
