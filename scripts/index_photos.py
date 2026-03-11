#!/usr/bin/env python
"""
CLI script: Index photos from a directory.

Usage:
    uv run python scripts/index_photos.py --photos-dir /path/to/photos
    uv run python scripts/index_photos.py --photos-dir /path/to/photos --no-captions
    uv run python scripts/index_photos.py --photos-dir /path/to/photos --force
"""
import argparse
import logging
import sys
import time
from pathlib import Path

# ── Make sure project root is on sys.path ─────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("index_photos")


def parse_args():
    p = argparse.ArgumentParser(description="Index photos for Photo AI")
    p.add_argument(
        "--photos-dir", "-d",
        type=Path,
        default=None,
        help="Path to photos directory (default: data/photos)",
    )
    p.add_argument(
        "--force", "-f",
        action="store_true",
        help="Re-index all photos, even if already indexed",
    )
    p.add_argument(
        "--no-captions",
        action="store_true",
        help="Skip BLIP caption generation (faster)",
    )
    p.add_argument(
        "--no-faces",
        action="store_true",
        help="Skip face detection",
    )
    p.add_argument(
        "--no-cluster",
        action="store_true",
        help="Skip clustering after indexing",
    )
    p.add_argument(
        "--batch-size-clip", type=int, default=None,
        help="CLIP batch size (default: 32, reduce if OOM)",
    )
    p.add_argument(
        "--batch-size-blip", type=int, default=None,
        help="BLIP batch size (default: 8, reduce if OOM)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    # Apply batch size overrides
    if args.batch_size_clip:
        import backend.config as cfg
        cfg.CLIP_BATCH_SIZE = args.batch_size_clip
        logger.info(f"CLIP batch size: {args.batch_size_clip}")

    if args.batch_size_blip:
        import backend.config as cfg
        cfg.BLIP_BATCH_SIZE = args.batch_size_blip
        logger.info(f"BLIP batch size: {args.batch_size_blip}")

    from backend.config import settings, PHOTOS_DIR

    photos_dir = args.photos_dir or settings.photos_dir or PHOTOS_DIR

    if not photos_dir.exists():
        logger.error(f"Photos directory does not exist: {photos_dir}")
        logger.info(f"Create it and add your photos: mkdir -p {photos_dir}")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("Photo AI — Indexing Pipeline")
    logger.info("=" * 60)
    logger.info(f"Photos dir : {photos_dir}")
    logger.info(f"Force      : {args.force}")
    logger.info(f"Captions   : {not args.no_captions}")
    logger.info(f"Faces      : {not args.no_faces}")
    logger.info("=" * 60)

    t0 = time.time()

    from backend.services.indexing_service import run_indexing

    result = run_indexing(
        photos_dir=photos_dir,
        force_reindex=args.force,
        caption=not args.no_captions,
        faces=not args.no_faces,
    )

    elapsed = time.time() - t0
    mins, secs = divmod(int(elapsed), 60)
    logger.info("=" * 60)
    logger.info(f"Status  : {result['status']}")
    logger.info(f"Indexed : {result.get('indexed', 0)} photos")
    logger.info(f"Time    : {mins}m {secs}s")

    if result["status"] == "error":
        logger.error(f"Error: {result.get('error')}")
        sys.exit(1)

    logger.info("Done! Start server: uv run python -m backend.main")


if __name__ == "__main__":
    main()
