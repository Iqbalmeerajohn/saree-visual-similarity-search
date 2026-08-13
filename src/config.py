"""Central configuration: paths, model identifiers and retrieval hyper-parameters.

Every tunable lives here so that `scripts/02_build_index.py` and the deployed app
cannot drift apart. `index/build_info.json` records the values actually used for
the committed artifacts.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Load `KEY=VALUE` lines from a git-ignored `.env`, for local development.

    Written by hand rather than pulling in `python-dotenv`, because the whole need
    is twenty lines and every added dependency is another thing that can re-resolve
    the environment (see constraints.txt for how that bit this project once).

    Real environment variables take precedence, so a platform secret -- a Hugging
    Face Space secret, for instance -- always wins over a stale local file. Values
    are never logged: a malformed line is skipped silently rather than echoed, since
    the content is by definition secret.
    """
    if not path.exists():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


def _load_streamlit_secrets() -> None:
    """Promote Streamlit secrets into the environment.

    Streamlit Community Cloud supplies runtime configuration through `st.secrets`
    (backed by a secrets.toml the platform injects, which is deliberately NOT in
    this repository). The rest of this codebase reads plain environment variables so
    that the CLI scripts work without Streamlit imported, so top-level secrets are
    copied across here.

    Guarded on every axis: Streamlit may not be installed (the build scripts run
    without it), and touching `st.secrets` raises when no secrets file exists at all.
    Existing environment variables win, and nothing is ever logged.
    """
    try:
        import streamlit as st
    except Exception:  # noqa: BLE001 - not a Streamlit context
        return
    try:
        secrets = st.secrets
        for key in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY",
                    "OPENAI_API_KEY", "OPENAI_BASE_URL", "LLM_PROVIDER",
                    "LLM_MODEL", "HF_TOKEN", "TORCH_THREADS"):
            if key in os.environ:
                continue
            if key in secrets:
                value = secrets[key]
                if isinstance(value, (str, int, float)) and str(value).strip():
                    os.environ[key] = str(value).strip()
    except Exception:  # noqa: BLE001 - no secrets configured; fall back to env
        return


_load_dotenv()
_load_streamlit_secrets()

DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "byrappa_tejas_31july.csv"
RAW_IMAGE_DIR = DATA_DIR / "raw_images"          # git-ignored, regenerable
DEAD_URL_PATH = DATA_DIR / "dead_urls.csv"

INDEX_DIR = ROOT / "index"
GLOBAL_INDEX_PATH = INDEX_DIR / "global.faiss"
TILE_EMB_PATH = INDEX_DIR / "tiles.npy"
COLOUR_FEAT_PATH = INDEX_DIR / "colour.npy"
METADATA_PATH = INDEX_DIR / "metadata.parquet"
BUILD_INFO_PATH = INDEX_DIR / "build_info.json"
THUMB_DIR = INDEX_DIR / "thumbs"

EVAL_DIR = ROOT / "eval"
GRID_DIR = EVAL_DIR / "grids"

# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #

# Fashion-domain fine-tuned SigLIP. Chosen over generic CLIP because on a corpus
# where every item is a saree, generic CLIP's leading dimensions encode
# "is a garment", which is constant across the corpus and carries no ranking
# signal. See README "Model choice".
SIGLIP_HF_REPO = "Marqo/marqo-fashionSigLIP"
SIGLIP_MODEL = f"hf-hub:{SIGLIP_HF_REPO}"
SIGLIP_EMBED_DIM = 768

# Optional complementary texture channel. Disabled by default: it roughly doubles
# query latency on free-tier CPU and the ablation in eval/results.md is the
# arbiter of whether it earns that cost.
DINOV2_MODEL = "facebook/dinov2-base"
USE_DINOV2 = os.getenv("USE_DINOV2", "0") == "1"

TORCH_THREADS = int(os.getenv("TORCH_THREADS", "4"))

# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #

WATERMARK_FRAC = (0.16, 0.13)   # (width, height) fraction cropped from top-left
MAX_QUERY_SIDE = 1024           # downscale user uploads before any work
THUMB_SIZE = 256

# Tile layout over the garment crop, as (x0, y0, x1, y1) fractions.
# Motivated by the dataset: median image is 935x1399, so a single 224px resize is
# a ~6x downsample that destroys the zari border and weave detail which is
# precisely what distinguishes these sarees.
TILES: tuple[tuple[float, float, float, float], ...] = (
    (0.00, 0.00, 1.00, 0.34),   # upper drape / shoulder pleats
    (0.00, 0.28, 1.00, 0.62),   # mid body
    (0.00, 0.56, 1.00, 0.90),   # lower body
    (0.00, 0.74, 1.00, 1.00),   # pallu / hem region
    (0.52, 0.30, 1.00, 0.95),   # right-hand fall: usually the pallu & border
)
N_TILES = len(TILES)

# --------------------------------------------------------------------------- #
# Colour descriptor
# --------------------------------------------------------------------------- #

HSV_BINS = (8, 4, 4)            # 128-d histogram over the garment mask only
PALETTE_K = 5
COLOUR_FEAT_DIM = HSV_BINS[0] * HSV_BINS[1] * HSV_BINS[2] + PALETTE_K * 4

# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #

STAGE1_CANDIDATES = 120         # FAISS recall depth before expensive reranking
DEFAULT_TOP_K = 8
MAX_TOP_K = 24
MAX_PER_SKU = 2                 # colourway families would otherwise flood a page

# Fusion weight presets. `balanced` is tuned by scripts/03_evaluate.py; the others
# are deliberate re-weightings exposed through the agent tool's `emphasis` enum.
WEIGHT_PRESETS: dict[str, dict[str, float]] = {
    "balanced": {"semantic": 0.40, "tile": 0.24, "colour": 0.28, "attribute": 0.08},
    "colour":   {"semantic": 0.24, "tile": 0.14, "colour": 0.56, "attribute": 0.06},
    "pattern":  {"semantic": 0.40, "tile": 0.44, "colour": 0.08, "attribute": 0.08},
    "fabric":   {"semantic": 0.44, "tile": 0.28, "colour": 0.10, "attribute": 0.18},
}
EMPHASIS_OPTIONS = tuple(WEIGHT_PRESETS)

# --------------------------------------------------------------------------- #
# Networking
# --------------------------------------------------------------------------- #

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
)
DOWNLOAD_WORKERS = 12
REQUEST_TIMEOUT = 25
MAX_QUERY_IMAGE_BYTES = 10 * 1024 * 1024

# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #

# Which LLM drives the agent. Provider and model are environment-configurable so a
# deployment can be repointed without a code change; see src/agent/llm.py.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
LLM_MODEL = os.getenv("LLM_MODEL", "")
AGENT_MAX_ITERATIONS = 4
