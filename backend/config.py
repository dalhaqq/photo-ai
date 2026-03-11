"""
Global configuration for Photo AI.
All paths, model names, and tunable parameters live here.
"""
from pathlib import Path
from pydantic_settings import BaseSettings


# ─── Directory Layout ────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent.parent          # project root
DATA_DIR = BASE_DIR / "data"

PHOTOS_DIR     = DATA_DIR / "photos"             # default photo source
THUMBNAILS_DIR = DATA_DIR / "thumbnails"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
INDEX_DIR      = DATA_DIR / "index"
FACES_DIR      = DATA_DIR / "faces"

# Ensure data dirs exist
for _d in [PHOTOS_DIR, THUMBNAILS_DIR, EMBEDDINGS_DIR, INDEX_DIR, FACES_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─── Database ────────────────────────────────────────────────────────────────

DB_PATH = DATA_DIR / "photos.db"

# ─── FAISS / Embedding Persistence ───────────────────────────────────────────

FAISS_INDEX_PATH    = INDEX_DIR / "photos.faiss"
EMBEDDINGS_NPY_PATH = EMBEDDINGS_DIR / "embeddings.npy"
PHOTO_IDS_NPY_PATH  = EMBEDDINGS_DIR / "photo_ids.npy"

FACE_INDEX_PATH     = INDEX_DIR / "faces.faiss"
FACE_IDS_NPY_PATH   = EMBEDDINGS_DIR / "face_ids.npy"

# ─── Model Names ─────────────────────────────────────────────────────────────

CLIP_MODEL_NAME       = "ViT-B-32"              # open-clip model name
CLIP_PRETRAINED       = "openai"                 # openai weights
CLIP_EMBEDDING_DIM    = 512

BLIP_MODEL_NAME       = "Salesforce/blip-image-captioning-base"
FLORENCE_MODEL_NAME   = "microsoft/Florence-2-large"
INSIGHTFACE_MODEL     = "buffalo_s"              # fast; use buffalo_l for higher accuracy

# ─── Processing Parameters ───────────────────────────────────────────────────

THUMBNAIL_SIZE        = (256, 256)
SUPPORTED_EXTENSIONS  = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff",
                          ".tif", ".webp", ".heic", ".heif", ".avif"}

CLIP_BATCH_SIZE       = 32       # reduce to 16 if GPU OOM
BLIP_BATCH_SIZE       = 8        # reduce to 4 if GPU OOM
THUMBNAIL_WORKERS     = 4        # parallel thumbnail threads

# ─── Search / Clustering ─────────────────────────────────────────────────────

SEARCH_TOP_K          = 50       # max results from FAISS before filtering
SIMILAR_TOP_K         = 12       # similar images count

DUPLICATE_THRESHOLD   = 0.98     # cosine similarity ≥ this → duplicate
FACE_CLUSTER_EPSILON  = 0.6      # DBSCAN eps for face clustering
FACE_MIN_SAMPLES      = 2
PHOTO_HDBSCAN_MIN     = 5        # min cluster size for photo clustering

# ─── App Settings (overridable via .env) ─────────────────────────────────────

class Settings(BaseSettings):
    host: str = "0.0.0.0"
    port: int = 8000
    photos_dir: Path = PHOTOS_DIR
    debug: bool = False
    caption_on_index: bool = True      # set False to skip BLIP (faster)
    face_on_index: bool = True         # set False to skip face detection
    max_caption_photos: int = 0        # 0 = no limit (caption all)

    class Config:
        env_file = ".env"
        env_prefix = "PHOTO_AI_"


settings = Settings()
