"""
Image captioning service.
Supports two backends selectable at runtime:
  - "blip"     : Salesforce/blip-image-captioning-base|large  (transformers)
  - "florence" : microsoft/Florence-2-base|large               (transformers)

Default model names (overridable via config):
  BLIP     -> BLIP_MODEL_NAME    (e.g. "Salesforce/blip-image-captioning-large")
  Florence -> FLORENCE_MODEL_NAME (e.g. "microsoft/Florence-2-large")
"""
from __future__ import annotations

import re
import logging
from pathlib import Path
from typing import List, Literal, Optional

import torch
from PIL import Image

from backend.config import BLIP_BATCH_SIZE, BLIP_MODEL_NAME, FLORENCE_MODEL_NAME

logger = logging.getLogger(__name__)

Backend = Literal["blip", "florence"]

# ── Per-backend state ─────────────────────────────────────────────────────────

_state: dict = {
    "backend": None,   # which backend is loaded
    "model": None,
    "processor": None,
    "device": None,
}


def _get_device() -> torch.device:
    if _state["device"] is None:
        _state["device"] = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _state["device"]


# ── Load / Unload ─────────────────────────────────────────────────────────────

def load_model(backend: Backend = "blip", model_name: Optional[str] = None):
    """
    Load the captioning model.
    Call this explicitly or let _ensure_loaded() call it on first use.

    Args:
        backend:    "blip" or "florence"
        model_name: Override the default HuggingFace model ID.
    """
    if _state["model"] is not None:
        if _state["backend"] == backend:
            return  # already loaded, correct backend
        unload_model()  # different backend requested — swap

    device = _get_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    if backend == "blip":
        name = model_name or BLIP_MODEL_NAME
        _load_blip(name, device, dtype)
    elif backend == "florence":
        name = model_name or FLORENCE_MODEL_NAME
        _load_florence(name, device, dtype)
    else:
        raise ValueError(f"Unknown caption backend: {backend!r}. Use 'blip' or 'florence'.")

    _state["backend"] = backend
    logger.info(f"Caption backend ready: {backend} ({name})")


def _load_blip(name: str, device: torch.device, dtype: torch.dtype):
    try:
        from transformers import BlipProcessor, BlipForConditionalGeneration
    except ImportError:
        raise ImportError("transformers not installed. Run: uv add transformers")

    logger.info(f"Loading BLIP model: {name} ...")
    _state["processor"] = BlipProcessor.from_pretrained(name)
    _state["model"] = BlipForConditionalGeneration.from_pretrained(
        name, torch_dtype=dtype
    ).to(device)
    _state["model"].eval()


def _patch_florence_cache(name: str):
    """
    Florence-2's bundled model code has bugs with transformers >= 4.45.
    Idempotently patches the cached files so the fix applies for every user.

    Bug 1 — processing_florence2.py:89
        `tokenizer.additional_special_tokens` → AttributeError on RobertaTokenizer
    Bug 2 — configuration_florence2.py:265
        `self.forced_bos_token_id` → AttributeError on Florence2LanguageConfig
    """
    import os
    import sys
    from pathlib import Path

    # HuggingFace stores custom model code in two locations:
    #   1. $HF_HOME/hub/models--<org>--<model>/snapshots/<revision>/  ← check_imports reads this
    #   2. $HF_HOME/modules/transformers_modules/<org>/<model-encoded>/<revision>/  ← runtime import
    # We must patch both: check_imports reads (1), then copies to (2) for importing.
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    org, model = name.split("/", 1)
    model_encoded = model.replace("-", "_hyphen_")

    # Collect all revision dirs from both locations
    revision_dirs = []

    # Location 1: hub snapshots (read by check_imports)
    hub_model_dir = hf_home / "hub" / f"models--{org}--{model}" / "snapshots"
    if hub_model_dir.exists():
        revision_dirs += [d for d in hub_model_dir.iterdir() if d.is_dir()]

    # Location 2: modules/transformers_modules (used at runtime)
    modules_root = hf_home / "modules" / "transformers_modules"
    modules_base = modules_root / org / model_encoded
    if not modules_base.exists():
        candidates = list(modules_root.glob(f"**/{model_encoded}"))
        if candidates:
            modules_base = candidates[0]
    if modules_base.exists():
        revision_dirs += [d for d in modules_base.iterdir() if d.is_dir()]

    if not revision_dirs:
        logger.debug(f"Florence-2 cache not found for {name}, skipping patch.")
        return

    _PATCHES = {
        "processing_florence2.py": [
            (
                "tokenizer.additional_special_tokens +",
                "list(getattr(tokenizer, 'additional_special_tokens', [])) +",
            ),
        ],
        "configuration_florence2.py": [
            (
                "if self.forced_bos_token_id is None",
                "if getattr(self, 'forced_bos_token_id', None) is None",
            ),
        ],
        "modeling_florence2.py": [
            # Stub out flash_attn imports so check_imports() doesn't fail.
            # The imports are guarded by is_flash_attn_2_available() so they never
            # execute at runtime, but check_imports() scans via regex regardless.
            (
                "if is_flash_attn_2_available():\n    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa",
                "if is_flash_attn_2_available():\n    index_first_axis = pad_input = unpad_input = None  # flash_attn stubbed",
            ),
            (
                "if is_flash_attn_2_available():\n    from flash_attn import flash_attn_func, flash_attn_varlen_func\n    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa",
                "if is_flash_attn_2_available():\n    flash_attn_func = flash_attn_varlen_func = None  # flash_attn stubbed\n    index_first_axis = pad_input = unpad_input = None  # flash_attn stubbed",
            ),
            # Add _supports_sdpa = False so transformers >= 4.45 doesn't crash.
            (
                "class Florence2ForConditionalGeneration(Florence2PreTrainedModel):",
                "class Florence2ForConditionalGeneration(Florence2PreTrainedModel):\n    _supports_sdpa = False",
            ),
            # Force linspace onto CPU to avoid meta-tensor crash during lazy init.
            (
                "dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths)*2)]",
                "dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths)*2, device='cpu')]",
            ),
            # transformers 5.x replaced tuple-of-tuples cache with Cache objects.
            # Use get_seq_length() for length, and layers[idx].keys/.values for kv access.
            (
                "past_key_values_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0",
                "past_key_values_length = (past_key_values[0][0].shape[2] if isinstance(past_key_values, (list, tuple)) else past_key_values.get_seq_length()) if past_key_values is not None else 0",
            ),
            # past_key_values[idx] for layer access is handled by the
            # EncoderDecoderCache.__getitem__ monkey-patch in _load_florence.
            # Lines 2197 and 2821 are identical — replace_all handles both.
            (
                "past_length = past_key_values[0][0].shape[2]",
                "past_length = (past_key_values[0][0].shape[2] if isinstance(past_key_values, (list, tuple)) else past_key_values.get_seq_length())",
            ),
        ],
    }

    patched_any = False
    for rev_dir in revision_dirs:
        for fname, replacements in _PATCHES.items():
            fpath = rev_dir / fname
            if not fpath.exists():
                continue
            original = fpath.read_text(encoding="utf-8")
            updated = original
            for old, new in replacements:
                updated = updated.replace(old, new)
            if updated != original:
                fpath.write_text(updated, encoding="utf-8")
                logger.info(f"Patched Florence-2 cache: {fpath.name} (in {rev_dir.name[:8]}...)")
                patched_any = True

    if patched_any:
        # Invalidate any already-imported florence modules so patched code is used
        for mod_name in list(sys.modules.keys()):
            if "florence" in mod_name.lower():
                sys.modules.pop(mod_name, None)


def _load_florence(name: str, device: torch.device, dtype: torch.dtype):
    try:
        from transformers import (
            AutoModelForCausalLM,
            AutoProcessor,
        )
    except ImportError:
        raise ImportError("transformers not installed. Run: uv add transformers")

    logger.info(f"Loading Florence-2 model: {name} ...")

    # Pre-download all Florence-2 Python files to the modules cache so the file
    # patcher can fix them BEFORE they get imported.
    try:
        from transformers.dynamic_module_utils import get_cached_module_file
        for py_file in ["configuration_florence2.py", "modeling_florence2.py", "processing_florence2.py"]:
            try:
                get_cached_module_file(name, py_file, trust_remote_code=True)
            except Exception:
                pass
    except ImportError:
        pass
    _patch_florence_cache(name)

    # Monkey-patch EncoderDecoderCache to support integer indexing.
    # Florence-2's model code was written for the old tuple-of-tuples cache format
    # (past_key_values[layer_idx] → (key, value)).  transformers 5.x returns an
    # EncoderDecoderCache object instead.  Adding __getitem__ bridges the gap.
    try:
        from transformers.cache_utils import EncoderDecoderCache

        class _KVTuple:
            """Mimics (key, value) tuple so Florence-2's attn code works unchanged."""
            __slots__ = ("_k", "_v")
            def __init__(self, k, v): self._k, self._v = k, v
            def __getitem__(self, i): return (self._k, self._v)[i]
            def __iter__(self):
                yield self._k
                yield self._v
            def __len__(self): return 2

        def _edc_getitem(self, layer_idx):
            layers = self.self_attention_cache.layers
            if layer_idx >= len(layers):
                return None  # no KV cached yet for this layer
            layer = layers[layer_idx]
            return _KVTuple(layer.keys, layer.values)

        # Always override — base Cache class may already have __getitem__ (from dict)
        # which would return wrong things for Florence-2's layer-index access pattern.
        EncoderDecoderCache.__getitem__ = _edc_getitem
        logger.debug("Monkey-patched EncoderDecoderCache.__getitem__ for Florence-2")
    except Exception as e:
        logger.warning(f"Could not patch EncoderDecoderCache: {e}")

    # Use Florence2Processor directly — it handles task token encoding correctly.
    logger.info("Step 1/3: Loading processor...")
    _state["processor"] = AutoProcessor.from_pretrained(name, trust_remote_code=True)
    logger.info("Step 2/3: Processor ready.")

    logger.info("Step 3/3: Loading model weights (may take 1-2 min)...")
    device_map = "cuda" if device.type == "cuda" else "cpu"
    try:
        _state["model"] = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype=dtype, trust_remote_code=True,
            attn_implementation="eager", device_map=device_map,
        )
    except Exception as e:
        logger.error(f"Model load failed: {type(e).__name__}: {e}", exc_info=True)
        raise
    _state["model"].eval()


def unload_model():
    """Free GPU memory."""
    if _state["model"] is not None:
        del _state["model"]
        del _state["processor"]
        _state["model"] = None
        _state["processor"] = None
        _state["backend"] = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Caption model unloaded.")


def _ensure_loaded(backend: Backend = "blip", model_name: Optional[str] = None):
    if _state["model"] is None or _state["backend"] != backend:
        load_model(backend, model_name)


# ── Single image ──────────────────────────────────────────────────────────────

def generate_caption(
    image_path: Path,
    backend: Backend = "blip",
    model_name: Optional[str] = None,
) -> Optional[str]:
    """Generate a caption for a single image."""
    _ensure_loaded(backend, model_name)
    try:
        img = Image.open(image_path).convert("RGB")
        return _caption_pil(img)
    except Exception as e:
        logger.warning(f"Caption failed for {image_path}: {e}")
        return None


def _caption_pil(img: Image.Image) -> Optional[str]:
    """Caption a single PIL image using whichever backend is loaded."""
    backend = _state["backend"]
    try:
        if backend == "blip":
            return _caption_pil_blip(img)
        elif backend == "florence":
            return _caption_pil_florence(img)
    except Exception as e:
        logger.warning(f"Caption generation failed: {e}")
    return None


def _caption_pil_blip(img: Image.Image) -> Optional[str]:
    device = _get_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    inputs = _state["processor"](images=img, return_tensors="pt").to(device, dtype=dtype)
    with torch.no_grad():
        out = _state["model"].generate(**inputs, max_new_tokens=50)
    return _state["processor"].decode(out[0], skip_special_tokens=True).strip()


def _caption_pil_florence(img: Image.Image) -> Optional[str]:
    device = _get_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    # Cap resolution to avoid OOM on small VRAM GPUs (e.g. RTX 3050)
    max_side = 768
    if img.width > max_side or img.height > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    prompt = "<CAPTION>"
    # _FlorenceProcessor returns a plain dict, not BatchEncoding — move tensors manually
    raw_inputs = _state["processor"](text=prompt, images=img, return_tensors="pt")
    inputs = {
        k: v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device)
        for k, v in raw_inputs.items()
    }
    with torch.no_grad():
        out = _state["model"].generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
        )
    raw = _state["processor"].batch_decode(out, skip_special_tokens=False)[0]
    result = _state["processor"].post_process_generation(
        raw, task=prompt, image_size=(img.width, img.height)
    )
    return result.get(prompt, "").strip()


# ── Batch ─────────────────────────────────────────────────────────────────────

def generate_captions_batch(
    image_paths: List[Path],
    batch_size: int = BLIP_BATCH_SIZE,
    backend: Backend = "blip",
    model_name: Optional[str] = None,
) -> List[Optional[str]]:
    """
    Generate captions for a list of images in GPU batches.
    Returns list of captions (None for failures).
    """
    _ensure_loaded(backend, model_name)
    results: List[Optional[str]] = [None] * len(image_paths)

    from tqdm import tqdm

    batches = range(0, len(image_paths), batch_size)
    for start in tqdm(batches, desc=f"{_state['backend']} captions", unit="batch", leave=False):
        batch_paths = image_paths[start: start + batch_size]
        images, valid_indices = [], []

        for i, p in enumerate(batch_paths):
            try:
                images.append(Image.open(p).convert("RGB"))
                valid_indices.append(start + i)
            except Exception:
                continue

        if not images:
            continue

        try:
            if _state["backend"] == "blip":
                _run_blip_batch(images, valid_indices, results)
            else:
                # Florence doesn't vectorise well — run one-by-one inside batch loop
                for j, global_idx in enumerate(valid_indices):
                    results[global_idx] = _caption_pil_florence(images[j])

        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            is_cuda_oom = isinstance(e, torch.cuda.OutOfMemoryError) or (
                "CUDA" in str(e) or "memory" in str(e).lower()
            )
            if is_cuda_oom:
                logger.warning(f"CUDA memory error on batch size {len(images)}, retrying one-by-one...")
                torch.cuda.empty_cache()
                for j, global_idx in enumerate(valid_indices):
                    try:
                        results[global_idx] = _caption_pil(images[j])
                    except Exception as inner_e:
                        logger.warning(f"Single-image caption failed: {inner_e}")
            else:
                logger.warning(f"Batch caption failed: {e}")

        except Exception as e:
            logger.warning(f"Batch caption failed: {e}")

    return results


def _run_blip_batch(images, valid_indices, results):
    device = _get_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    inputs = _state["processor"](
        images=images, return_tensors="pt", padding=True
    ).to(device, dtype=dtype)
    with torch.no_grad():
        out = _state["model"].generate(**inputs, max_new_tokens=50)
    for j, global_idx in enumerate(valid_indices):
        caption = _state["processor"].decode(out[j], skip_special_tokens=True)
        results[global_idx] = caption.strip()
