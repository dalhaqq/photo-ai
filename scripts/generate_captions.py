#!/usr/bin/env python
"""
Generate captions for photos using BLIP or Florence-2.

Usage:
    uv run python scripts/generate_captions.py                          # BLIP, uncaptioned only
    uv run python scripts/generate_captions.py --model florence         # Florence-2-large
    uv run python scripts/generate_captions.py --model blip-large       # BLIP-large
    uv run python scripts/generate_captions.py --all                    # re-caption everything
    uv run python scripts/generate_captions.py --photo-id 42            # single photo
    uv run python scripts/generate_captions.py --batch-size 4           # smaller batch (low VRAM)

Model shortcuts:
    blip          -> Salesforce/blip-image-captioning-base   (default, fast)
    blip-large    -> Salesforce/blip-image-captioning-large  (better quality)
    florence      -> microsoft/Florence-2-large               (best quality)
    florence-base -> microsoft/Florence-2-base                (lighter Florence)
    Or pass any HuggingFace model ID directly with --model-name.
"""
import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("generate_captions")


MODEL_SHORTCUTS = {
    "blip":          ("blip",     "Salesforce/blip-image-captioning-base"),
    "blip-large":    ("blip",     "Salesforce/blip-image-captioning-large"),
    "florence":      ("florence", "microsoft/Florence-2-large"),
    "florence-base": ("florence", "microsoft/Florence-2-base"),
}


def parse_args():
    p = argparse.ArgumentParser(description="Generate captions for photos (BLIP or Florence-2)")
    p.add_argument("--model", default="blip",
                   metavar="SHORTCUT",
                   help="Model shortcut: blip (default), blip-large, florence, florence-base")
    p.add_argument("--model-name", default=None,
                   metavar="HF_MODEL_ID",
                   help="Override with any HuggingFace model ID (requires --backend too)")
    p.add_argument("--backend", default=None, choices=["blip", "florence"],
                   help="Backend to use when --model-name is set")
    p.add_argument("--all", action="store_true",
                   help="Re-caption all photos (default: only uncaptioned)")
    p.add_argument("--photo-id", type=int, metavar="ID",
                   help="Caption a single photo by its database ID")
    p.add_argument("--batch-size", type=int, default=None,
                   help="Override batch size (default: from config)")
    p.add_argument("--save-every", type=int, default=10, metavar="N",
                   help="Commit to DB every N photos (default: 10, 0 = save all at end)")
    return p.parse_args()


def main():
    args = parse_args()

    from backend.database import get_sync_db
    from backend.services.caption_service import generate_captions_batch, unload_model
    from backend.config import BLIP_BATCH_SIZE

    # Resolve backend + model_name
    if args.model_name:
        backend = args.backend or "blip"
        model_name = args.model_name
    else:
        if args.model not in MODEL_SHORTCUTS:
            logger.error(
                f"Unknown model shortcut: {args.model!r}\n"
                f"Available: {', '.join(MODEL_SHORTCUTS)}"
            )
            sys.exit(1)
        backend, model_name = MODEL_SHORTCUTS[args.model]

    batch_size = args.batch_size or BLIP_BATCH_SIZE
    logger.info(f"Backend: {backend} | Model: {model_name}")

    conn = get_sync_db()

    # ── Fetch target photos ──────────────────────────────────────────────────
    if args.photo_id is not None:
        rows = conn.execute(
            "SELECT id, path FROM photos WHERE id = ?", (args.photo_id,)
        ).fetchall()
        if not rows:
            logger.error(f"Photo with id={args.photo_id} not found in database.")
            conn.close()
            sys.exit(1)
    elif args.all:
        rows = conn.execute("SELECT id, path FROM photos ORDER BY id").fetchall()
    else:
        rows = conn.execute(
            "SELECT id, path FROM photos WHERE caption IS NULL OR caption = '' ORDER BY id"
        ).fetchall()

    if not rows:
        logger.info("No photos to caption.")
        conn.close()
        return

    logger.info(f"Captioning {len(rows)} photo(s) with batch_size={batch_size}...")

    photo_ids = [r["id"] for r in rows]
    photo_paths = [Path(r["path"]) for r in rows]

    # Filter out missing files
    valid = [(pid, p) for pid, p in zip(photo_ids, photo_paths) if p.exists()]
    missing = len(photo_ids) - len(valid)
    if missing:
        logger.warning(f"Skipping {missing} photo(s) with missing files.")

    if not valid:
        logger.error("No valid photo files found.")
        conn.close()
        sys.exit(1)

    valid_ids, valid_paths = zip(*valid)
    valid_ids = list(valid_ids)
    valid_paths = list(valid_paths)

    save_every = args.save_every if args.save_every > 0 else len(valid_ids)
    updated = 0
    failed = 0
    total = len(valid_ids)
    captions = []

    # ── Generate + save in chunks ────────────────────────────────────────────
    for chunk_start in range(0, total, save_every):
        chunk_ids = valid_ids[chunk_start: chunk_start + save_every]
        chunk_paths = valid_paths[chunk_start: chunk_start + save_every]

        chunk_captions = generate_captions_batch(
            chunk_paths,
            batch_size=batch_size,
            backend=backend,
            model_name=model_name,
        )
        captions.extend(chunk_captions)

        for pid, caption in zip(chunk_ids, chunk_captions):
            if caption:
                conn.execute("UPDATE photos SET caption=? WHERE id=?", (caption, pid))
                updated += 1
            else:
                failed += 1

        conn.commit()
        done = min(chunk_start + save_every, total)
        logger.info(f"Saved {done}/{total} — updated: {updated}, failed: {failed}")

    conn.close()
    unload_model()

    logger.info(f"Done. Updated: {updated}, Failed: {failed}")
    if args.photo_id and captions and captions[0]:
        logger.info(f"Caption: \"{captions[0]}\"")


if __name__ == "__main__":
    main()
