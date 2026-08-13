"""Image and text encoders built on Marqo-FashionSigLIP.

A single lazily-initialised singleton holds the model so that Streamlit reruns and
repeated tool calls never reload 800 MB of weights.

Two implementation notes that are load-bearing rather than incidental:

Transform. FashionSigLIP's preprocessing is `Resize((224, 224))` in "squash" mode
followed by normalisation -- a square squash with **no centre crop**. That matters
here: the CLIP-family default of `Resize(shorter_side) + CenterCrop` would slice
the top and bottom off a 2:3 portrait saree and discard the pallu, one of the most
discriminative regions in this catalogue. We build the transform explicitly from
the model's published `preprocess_cfg` so this cannot silently change.

Weight loading. Weights are streamed tensor-by-tensor out of the safetensors file
into a pre-built architecture skeleton rather than going through
`create_model_and_transforms`. This was originally forced by two failures on the
development machine -- a torch/safetensors ABI access violation, and a ~2.4 GB
peak that would not fit in available RAM -- but it is kept because it is simply
better: peak memory is the model itself (~1.2 GB) plus one tensor, and it does not
depend on a fragile torch/safetensors version pairing. The 314-tensor key match is
asserted, so a wrong or partial checkpoint fails loudly instead of silently
serving a randomly-initialised model.
"""

from __future__ import annotations

import gc
import logging
import threading
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from src.config import SIGLIP_EMBED_DIM, SIGLIP_HF_REPO, SIGLIP_MODEL, TORCH_THREADS

log = logging.getLogger(__name__)

_LOCK = threading.Lock()
_ENCODER: "SigLipEncoder | None" = None

# Architecture skeleton that Marqo-FashionSigLIP fine-tunes. Confirmed against the
# model's own open_clip_config.json (vit_base_patch16_siglip_224, embed_dim 768).
_ARCH = "ViT-B-16-SigLIP"
_CKPT_FILE = "open_clip_model.safetensors"
_EXPECTED_TENSORS = 314

# Small on purpose: the deployment target is a free-tier CPU box and the
# development machine had ~1.4 GB free RAM.
DEFAULT_BATCH = 6


@dataclass
class SigLipEncoder:
    """Wraps Marqo-FashionSigLIP for image and text encoding."""

    model: torch.nn.Module
    preprocess: object
    tokenizer: object | None
    dim: int = SIGLIP_EMBED_DIM

    @property
    def text_available(self) -> bool:
        return self.tokenizer is not None

    @torch.no_grad()
    def encode_images(
        self, images: list[Image.Image], batch_size: int = DEFAULT_BATCH
    ) -> np.ndarray:
        """Encode PIL images to L2-normalised float32 vectors, shape (N, dim)."""
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)

        outputs: list[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            batch = torch.stack([self.preprocess(im) for im in chunk])  # type: ignore[operator]
            features = self.model.encode_image(batch)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            outputs.append(features.cpu().numpy().astype(np.float32))
        return np.concatenate(outputs, axis=0)

    @torch.no_grad()
    def encode_text(self, prompts: list[str]) -> np.ndarray:
        """Encode text prompts into the shared space. Used by the text-search tool."""
        if self.tokenizer is None:
            raise RuntimeError("Text tower unavailable: tokenizer failed to load.")
        tokens = self.tokenizer(prompts)  # type: ignore[operator]
        features = self.model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return features.cpu().numpy().astype(np.float32)


def _stream_weights(model: torch.nn.Module) -> int:
    """Copy checkpoint tensors into `model` one at a time. Returns tensors loaded."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(SIGLIP_HF_REPO, _CKPT_FILE)
    own = dict(model.state_dict())
    loaded = 0

    with safe_open(path, framework="np") as handle:
        available = set(handle.keys())
        for key, target in own.items():
            if key not in available:
                continue
            array = handle.get_tensor(key)
            if target.numel() != array.size:
                log.warning("shape mismatch for %s: %s vs %s", key, target.shape, array.shape)
                continue
            with torch.no_grad():
                tensor = torch.from_numpy(np.ascontiguousarray(array))
                target.copy_(tensor.reshape(target.shape))
            loaded += 1
            del array

    gc.collect()
    return loaded


def _build() -> SigLipEncoder:
    import open_clip

    log.info("building %s skeleton", _ARCH)
    model = open_clip.create_model(_ARCH, pretrained=None)
    model.eval()

    loaded = _stream_weights(model)
    if loaded != _EXPECTED_TENSORS:
        raise RuntimeError(
            f"Loaded {loaded}/{_EXPECTED_TENSORS} weight tensors from "
            f"{SIGLIP_HF_REPO}. Refusing to serve a partially-initialised model."
        )
    log.info("loaded %d weight tensors", loaded)

    # Must be set *after* model construction: setting it before triggered a
    # reproducible OpenMP access violation on an 8-logical-core Windows box.
    torch.set_num_threads(TORCH_THREADS)

    preprocess = open_clip.image_transform(
        224,
        is_train=False,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        resize_mode="squash",
        interpolation="bicubic",
    )

    tokenizer: object | None
    try:
        tokenizer = open_clip.get_tokenizer(SIGLIP_MODEL)
    except Exception as exc:  # noqa: BLE001 - text search degrades; image search must not
        log.warning("tokenizer unavailable, text search disabled: %s", exc)
        tokenizer = None

    return SigLipEncoder(model=model, preprocess=preprocess, tokenizer=tokenizer)


def get_encoder() -> SigLipEncoder:
    """Process-wide singleton encoder."""
    global _ENCODER
    if _ENCODER is None:
        with _LOCK:
            if _ENCODER is None:
                _ENCODER = _build()
    return _ENCODER


def embed_prepared(prepared, encoder: SigLipEncoder | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Encode one `Prepared` image into (global_vector, tile_vectors).

    `global_vector` is the renormalised mean of the global-crop and tile vectors.
    Averaging gives a single vector that already carries some tile detail for the
    fast FAISS stage, while the individual tile vectors are retained for the
    max-similarity rerank where the fine-grained comparison actually happens.
    """
    encoder = encoder or get_encoder()
    vectors = encoder.encode_images([prepared.garment, *prepared.tiles])

    global_vec = vectors.mean(axis=0)
    norm = float(np.linalg.norm(global_vec))
    if norm > 1e-8:
        global_vec = global_vec / norm
    return global_vec.astype(np.float32), vectors[1:].astype(np.float32)
