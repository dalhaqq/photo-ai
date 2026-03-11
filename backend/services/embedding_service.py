"""
CLIP embedding service using open-clip-torch.
Handles GPU batching for fast inference on RTX 3050.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import warnings

import numpy as np
import torch
from PIL import Image

# Allow images up to ~200MP before raising; we'll pre-downscale anything huge anyway
Image.MAX_IMAGE_PIXELS = 200_000_000

from backend.config import (
    CLIP_BATCH_SIZE,
    CLIP_EMBEDDING_DIM,
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED,
)

logger = logging.getLogger(__name__)

# ─── Singleton model state ────────────────────────────────────────────────────

_model = None
_preprocess = None
_tokenizer = None
_device: Optional[torch.device] = None


def get_device() -> torch.device:
    global _device
    if _device is None:
        if torch.cuda.is_available():
            _device = torch.device("cuda")
            logger.info(f"CLIP using GPU: {torch.cuda.get_device_name(0)}")
        else:
            _device = torch.device("cpu")
            logger.warning("CLIP running on CPU — indexing will be slow")
    return _device


def load_model():
    """Load CLIP model (called once at startup)."""
    global _model, _preprocess, _tokenizer

    if _model is not None:
        return

    try:
        import open_clip  # type: ignore
    except ImportError:
        raise ImportError("open-clip-torch not installed. Run: uv add open-clip-torch")

    logger.info(f"Loading CLIP {CLIP_MODEL_NAME} ({CLIP_PRETRAINED})...")
    device = get_device()

    _model, _, _preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME,
        pretrained=CLIP_PRETRAINED,
        device=device,
    )
    _tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)
    _model.eval()
    logger.info("CLIP model loaded.")


def _ensure_loaded():
    if _model is None:
        load_model()


# ─── Encoding ────────────────────────────────────────────────────────────────

def encode_text(text: str) -> np.ndarray:
    """Encode a text string → normalized float32 vector (512,)."""
    _ensure_loaded()
    device = get_device()

    tokens = _tokenizer([text]).to(device)  # type: ignore
    with torch.no_grad(), torch.amp.autocast(device.type):
        embedding = _model.encode_text(tokens)  # type: ignore
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)

    return embedding.cpu().float().numpy()[0]


def encode_image(image_path: Path) -> Optional[np.ndarray]:
    """Encode a single image → normalized float32 vector (512,)."""
    _ensure_loaded()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            img = Image.open(image_path)
            img.load()
        img = img.convert("RGB")
        w, h = img.size
        if w * h > 50_000_000:
            scale = (50_000_000 / (w * h)) ** 0.5
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        tensor = _preprocess(img).unsqueeze(0).to(get_device())  # type: ignore
        with torch.no_grad(), torch.amp.autocast(get_device().type):
            embedding = _model.encode_image(tensor)  # type: ignore
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        return embedding.cpu().float().numpy()[0]
    except Exception as e:
        logger.warning(f"Failed to encode {image_path}: {e}")
        return None


def encode_images_batch(
    image_paths: List[Path],
    batch_size: int = CLIP_BATCH_SIZE,
) -> List[Optional[np.ndarray]]:
    """
    Encode a list of images in GPU batches.
    Returns a list of arrays (or None for failed images).
    """
    _ensure_loaded()
    device = get_device()
    results: List[Optional[np.ndarray]] = [None] * len(image_paths)

    # Pre-load images (can be parallelized with ThreadPoolExecutor)
    _MAX_PIXELS = 50_000_000  # pre-downscale above ~50MP to avoid RAM spikes

    def safe_load(path: Path):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                img = Image.open(path)
                img.load()  # force decode now while warning is suppressed
            img = img.convert("RGB")
            w, h = img.size
            if w * h > _MAX_PIXELS:
                scale = (_MAX_PIXELS / (w * h)) ** 0.5
                img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
            return _preprocess(img)  # type: ignore
        except Exception as e:
            logger.debug(f"Skipping {path.name}: {e}")
            return None

    from tqdm import tqdm

    batches = range(0, len(image_paths), batch_size)
    for start in tqdm(batches, desc="CLIP embeddings", unit="batch", leave=False):
        batch_paths = image_paths[start : start + batch_size]
        tensors = []
        valid_indices = []

        for i, p in enumerate(batch_paths):
            t = safe_load(p)
            if t is not None:
                tensors.append(t)
                valid_indices.append(start + i)

        if not tensors:
            continue

        batch_tensor = torch.stack(tensors).to(device)
        with torch.no_grad(), torch.amp.autocast(device.type):
            embeddings = _model.encode_image(batch_tensor)  # type: ignore
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

        emb_np = embeddings.cpu().float().numpy()
        for j, global_idx in enumerate(valid_indices):
            results[global_idx] = emb_np[j]

    return results


def encode_image_pil(img: Image.Image) -> Optional[np.ndarray]:
    """Encode a PIL image (e.g. already open in memory)."""
    _ensure_loaded()
    try:
        tensor = _preprocess(img.convert("RGB")).unsqueeze(0).to(get_device())  # type: ignore
        with torch.no_grad(), torch.amp.autocast(get_device().type):
            embedding = _model.encode_image(tensor)  # type: ignore
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        return embedding.cpu().float().numpy()[0]
    except Exception as e:
        logger.warning(f"Failed to encode PIL image: {e}")
        return None
