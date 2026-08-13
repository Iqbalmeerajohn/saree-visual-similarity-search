"""Concurrent, resumable image download from the merchant CDN.

The dataset supplies URLs rather than image bytes, so this stage is part of the
pipeline rather than a one-off convenience. Roughly 3% of the URLs are dead; they
are recorded in `data/dead_urls.csv` and excluded from the index instead of
failing the build.
"""

from __future__ import annotations

import io
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests
from PIL import Image, ImageOps

from src.config import (
    DEAD_URL_PATH,
    DOWNLOAD_WORKERS,
    MAX_QUERY_IMAGE_BYTES,
    RAW_IMAGE_DIR,
    REQUEST_TIMEOUT,
    USER_AGENT,
)

log = logging.getLogger(__name__)

_ALLOWED_SCHEMES = ("http://", "https://")


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "image/*,*/*"})
    adapter = requests.adapters.HTTPAdapter(
        max_retries=requests.adapters.Retry(
            total=3, backoff_factor=0.6, status_forcelist=(429, 500, 502, 503, 504)
        ),
        pool_maxsize=DOWNLOAD_WORKERS * 2,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


@dataclass
class FetchResult:
    image_id: str
    url: str
    ok: bool
    path: Path | None = None
    error: str = ""


def fetch_image_bytes(url: str, session: requests.Session | None = None) -> bytes:
    """Fetch a single image with validation. Raises ValueError on any rejection.

    Used both by the offline downloader and by the app's URL input path, so the
    same validation rules apply to catalogue images and reviewer-supplied links.
    """
    if not url.lower().startswith(_ALLOWED_SCHEMES):
        raise ValueError("Only http:// and https:// links are supported.")

    session = session or make_session()
    response = session.get(url, timeout=REQUEST_TIMEOUT, stream=True)
    if response.status_code != 200:
        raise ValueError(f"HTTP {response.status_code}")

    content_type = response.headers.get("Content-Type", "")
    declared = response.headers.get("Content-Length")
    if declared and int(declared) > MAX_QUERY_IMAGE_BYTES:
        raise ValueError("Image is larger than 10 MB.")

    chunks, total = [], 0
    for chunk in response.iter_content(65_536):
        total += len(chunk)
        if total > MAX_QUERY_IMAGE_BYTES:
            raise ValueError("Image is larger than 10 MB.")
        chunks.append(chunk)
    payload = b"".join(chunks)

    if not payload:
        raise ValueError("Empty response body.")
    if content_type and not content_type.startswith("image/"):
        # Some CDNs mislabel; only reject when the bytes also fail to parse.
        try:
            Image.open(io.BytesIO(payload)).verify()
        except Exception as exc:  # noqa: BLE001 - surfaced as a friendly message
            raise ValueError(
                "That link did not return an image. It may be a webpage rather "
                "than a direct image link."
            ) from exc
    return payload


def decode_image(payload: bytes) -> Image.Image:
    """Decode bytes to an RGB PIL image, honouring EXIF orientation.

    `exif_transpose` matters: portrait photos from phones carry a rotation flag,
    and embedding a sideways saree ruins every result.
    """
    image = Image.open(io.BytesIO(payload))
    image.load()
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def _fetch_one(row: tuple[str, str], session: requests.Session, out_dir: Path) -> FetchResult:
    image_id, url = row
    target = out_dir / f"{image_id}.webp"
    if target.exists() and target.stat().st_size > 0:
        return FetchResult(image_id, url, True, target)
    try:
        payload = fetch_image_bytes(url, session)
        image = decode_image(payload)
        image.save(target, "WEBP", quality=92)
        return FetchResult(image_id, url, True, target)
    except Exception as exc:  # noqa: BLE001 - recorded, never fatal
        return FetchResult(image_id, url, False, None, f"{type(exc).__name__}: {exc}")


def download_catalogue_images(
    catalogue: pd.DataFrame, out_dir: Path = RAW_IMAGE_DIR
) -> pd.DataFrame:
    """Download every catalogue image, skipping files already present.

    Returns the catalogue filtered to successfully downloaded rows, with a
    `local_path` column added. Dead URLs are written to `data/dead_urls.csv`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    session = make_session()
    rows = list(zip(catalogue["image_id"], catalogue["image_url"]))

    with ThreadPoolExecutor(DOWNLOAD_WORKERS) as pool:
        results = list(pool.map(lambda r: _fetch_one(r, session, out_dir), rows))

    ok = {r.image_id: r.path for r in results if r.ok}
    dead = [r for r in results if not r.ok]

    if dead:
        DEAD_URL_PATH.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [{"image_id": r.image_id, "image_url": r.url, "error": r.error} for r in dead]
        ).to_csv(DEAD_URL_PATH, index=False)

    log.info("downloaded %d / %d images (%d unreachable)", len(ok), len(rows), len(dead))

    kept = catalogue[catalogue["image_id"].isin(ok)].copy()
    kept["local_path"] = [str(ok[i]) for i in kept["image_id"]]
    return kept.reset_index(drop=True)
