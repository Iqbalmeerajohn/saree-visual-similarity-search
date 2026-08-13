"""Stage 1: fetch every catalogue image referenced by the product feed.

Resumable -- already-downloaded files are skipped, so an interrupted run can be
re-issued safely.

    python scripts/01_download_images.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import RAW_IMAGE_DIR  # noqa: E402
from src.data.catalogue import load_catalogue  # noqa: E402
from src.data.download import download_catalogue_images  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("download")


def main() -> None:
    catalogue = load_catalogue()
    log.info("feed rows: %d | distinct SKUs: %d", len(catalogue), catalogue["sku"].nunique())

    kept = download_catalogue_images(catalogue, RAW_IMAGE_DIR)

    log.info("usable images: %d", len(kept))
    log.info("unreachable:   %d", len(catalogue) - len(kept))
    total_mb = sum(Path(p).stat().st_size for p in kept["local_path"]) / 1_048_576
    log.info("on disk:       %.1f MB", total_mb)


if __name__ == "__main__":
    main()
