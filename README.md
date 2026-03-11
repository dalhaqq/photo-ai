# Photo AI — Local AI Photo Management

A production-quality, fully **offline** photo management system similar to Google Photos.
Runs entirely on your laptop — no internet required after initial model download.

```
RTX 3050 · 16GB RAM · Windows/Linux · Python 3.12
```

---

## Features

| Feature | Details |
|---|---|
| **Semantic Search** | "sunset beach", "family dinner", "screenshot" — powered by CLIP |
| **Auto Captions** | BLIP generates natural-language descriptions for every photo |
| **Face Recognition** | InsightFace detects and clusters faces → People view |
| **Image Similarity** | Click any photo → find visually similar ones |
| **Smart Albums** | Auto-categories: Food, Travel, Nature, Selfies, Screenshots… |
| **Photo Clustering** | HDBSCAN groups embeddings into visual themes |
| **Duplicate Detection** | Cosine similarity finds near-identical photos |
| **Timeline View** | Browse by year/month/day using EXIF timestamps |
| **Map View** | GPS-tagged photos on an interactive Leaflet map |
| **Manual Albums** | Create and manage custom albums |

---

## Quick Start

### 1. Prerequisites

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh   # Linux/Mac
# or on Windows (PowerShell):
# irm https://astral.sh/uv/install.ps1 | iex
```

### 2. Clone & Setup

```bash
cd photo-ai

# Install Python 3.12 (ML library compatibility)
uv python install 3.12

# Install base dependencies
uv sync
```

### 3. Install PyTorch with CUDA (RTX 3050 — CUDA 12.1)

```bash
# CUDA 12.1 (check your CUDA version with: nvidia-smi)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Or CUDA 12.4:
# uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Verify GPU is detected:
uv run python -c "import torch; print(torch.cuda.get_device_name(0))"
```

### 4. (Optional) Install Face Recognition

```bash
# InsightFace requires onnxruntime for inference
uv pip install insightface onnxruntime-gpu
# CPU-only alternative:
# uv pip install insightface onnxruntime
```

### 5. Add Your Photos

```bash
# Option A: Copy photos into the default directory
# Windows:
xcopy /s /e "C:\Users\you\Pictures" "data\photos\"
# Linux:
cp -r ~/Pictures/* data/photos/

# Option B: Point to existing directory via .env
echo "PHOTO_AI_PHOTOS_DIR=C:/Users/you/Pictures" > .env
```

### 6. Index Your Photos

```bash
# Full indexing (CLIP + BLIP captions + faces)
uv run python scripts/index_photos.py

# Point to a specific directory
uv run python scripts/index_photos.py --photos-dir "C:/Users/you/Pictures"

# Fast mode — skip captions (BLIP) for speed
uv run python scripts/index_photos.py --no-captions

# Re-index everything from scratch
uv run python scripts/index_photos.py --force
```

**Expected time** (RTX 3050, CUDA):
- 4,000 photos with captions: ~6–8 minutes
- 4,000 photos no captions: ~3–4 minutes
- 20,000 photos with captions: ~25–35 minutes

### 7. Start the Server

```bash
uv run python -m backend.main
```

Open **http://localhost:8000** in your browser.

---

## Configuration

Create a `.env` file in the project root:

```env
# Server
PHOTO_AI_HOST=0.0.0.0
PHOTO_AI_PORT=8000
PHOTO_AI_DEBUG=false

# Photo source directory (use forward slashes even on Windows)
PHOTO_AI_PHOTOS_DIR=C:/Users/you/Pictures

# AI options
PHOTO_AI_CAPTION_ON_INDEX=true   # set false to skip BLIP (faster)
PHOTO_AI_FACE_ON_INDEX=true      # set false to skip face detection
```

---

## CLI Scripts

### `scripts/index_photos.py` — Main indexing pipeline

```
Options:
  --photos-dir DIR      Path to photos (default: data/photos)
  --force               Re-index all photos from scratch
  --no-captions         Skip BLIP captioning (faster indexing)
  --no-faces            Skip face detection
  --batch-size-clip N   CLIP batch size (default 32, reduce to 16 if OOM)
  --batch-size-blip N   BLIP batch size (default 8, reduce to 4 if OOM)
```

### `scripts/rebuild_index.py` — Rebuild FAISS without re-running CLIP

```
Options:
  --recluster             Re-run HDBSCAN photo clustering
  --rebuild-smart-albums  Rebuild auto smart albums
  --dedup                 Re-run duplicate detection
```

### `scripts/detect_faces.py` — Run face detection independently

```
Options:
  --all              Re-detect faces in all photos
  --recluster-only   Skip detection, just re-run face clustering
```

---

## Project Structure

```
photo-ai/
├── backend/
│   ├── main.py                  # FastAPI app + all API routes
│   ├── config.py                # Paths, model names, tuning params
│   ├── database.py              # SQLite schema (aiosqlite)
│   ├── models.py                # Pydantic request/response schemas
│   └── services/
│       ├── embedding_service.py # CLIP via open-clip-torch (GPU)
│       ├── caption_service.py   # BLIP image captioning (GPU)
│       ├── face_service.py      # InsightFace + DBSCAN clustering
│       ├── exif_service.py      # EXIF/GPS extraction (Pillow)
│       ├── indexing_service.py  # Full indexing pipeline
│       ├── search_service.py    # FAISS vector search
│       ├── clustering_service.py# HDBSCAN + smart albums
│       └── duplicate_service.py # Near-duplicate detection
├── frontend/
│   ├── index.html               # SPA (Tailwind CDN + Vanilla JS)
│   └── styles.css               # Custom styles
├── scripts/
│   ├── index_photos.py          # Full indexing CLI
│   ├── rebuild_index.py         # Rebuild FAISS / recluster
│   └── detect_faces.py          # Face detection CLI
├── data/
│   ├── photos/                  # Default photo directory
│   ├── thumbnails/              # 256x256 JPEG thumbnails (auto)
│   ├── embeddings/              # embeddings.npy + photo_ids.npy
│   ├── index/                   # FAISS index file
│   └── faces/                   # Face crop images
├── .env                         # Your local config (create this)
├── pyproject.toml
├── IMPLEMENTATION_PLAN.md       # Architecture + progress tracker
└── README.md
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Frontend SPA |
| GET | `/api/stats` | System statistics |
| GET | `/api/photos` | Paginated photo list |
| GET | `/api/photos/{id}` | Photo detail + faces |
| GET | `/api/photos/{id}/similar` | Similar photos (FAISS) |
| GET | `/api/thumbnail/{id}` | 256px thumbnail |
| GET | `/api/full/{id}` | Full-size image |
| POST | `/api/search` | Semantic text search |
| GET | `/api/timeline` | Photos grouped by date |
| GET | `/api/map` | GPS-tagged photos |
| GET | `/api/people` | Face clusters |
| GET | `/api/people/{id}` | Person's photos |
| PUT | `/api/people/{id}` | Rename person |
| GET | `/api/albums` | All albums |
| POST | `/api/albums` | Create album |
| GET | `/api/albums/{id}` | Album photos |
| POST | `/api/albums/smart/rebuild` | Rebuild smart albums |
| GET | `/api/clusters` | HDBSCAN clusters |
| GET | `/api/duplicates` | Duplicate groups |
| POST | `/api/index` | Trigger indexing (background) |
| GET | `/api/index/status` | Indexing progress |

---

## Performance Tuning

### GPU Out-of-Memory

Reduce batch sizes in `backend/config.py` or via CLI:

```bash
uv run python scripts/index_photos.py --batch-size-clip 16 --batch-size-blip 4
```

Or edit `backend/config.py`:
```python
CLIP_BATCH_SIZE = 16   # default 32
BLIP_BATCH_SIZE = 4    # default 8
```

### Speed vs Features Tradeoffs

| Mode | Time (4k photos) | Features |
|------|-----------------|----------|
| Full (CLIP+BLIP+faces) | ~8 min | All |
| No captions | ~4 min | No descriptions |
| No faces | ~6 min | No People view |
| CLIP only | ~2 min | Search only |

### Scaling to 50k+ Photos

The `IndexFlatIP` is exact-search and handles ~100k fine.
For 500k+, switch to approximate IVF in `search_service.py`:

```python
# In save_index():
quantizer = faiss.IndexFlatIP(512)
index = faiss.IndexIVFFlat(quantizer, 512, 2048, faiss.METRIC_INNER_PRODUCT)
index.train(embeddings)   # needs ~10k+ vectors to train
```

---

## Troubleshooting

**`torch.cuda.is_available()` returns False**
```bash
# Install the CUDA version of PyTorch (step 3 above)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**InsightFace model download fails**
- First run requires internet to download `buffalo_s` (~170MB)
- Model is cached in `~/.insightface/models/`
- Re-run once connected, subsequent runs are offline

**BLIP crashes with OOM**
```bash
uv run python scripts/index_photos.py --batch-size-blip 2
# Or skip captions entirely:
uv run python scripts/index_photos.py --no-captions
```

**`Module not found` errors**
```bash
# Make sure you're running from the project root
cd /path/to/photo-ai
uv run python scripts/index_photos.py
```

**Slow indexing on CPU**
- Ensure CUDA PyTorch is installed (nvidia-smi should show GPU)
- CPU CLIP is ~10x slower

---

## Tech Stack

| Component | Library |
|-----------|---------|
| Backend | FastAPI + Uvicorn |
| AI Embeddings | open-clip-torch (ViT-B/32, openai weights) |
| AI Captioning | transformers BLIP-base |
| Face Detection | InsightFace (buffalo_s) + DBSCAN |
| Vector Search | FAISS IndexFlatIP |
| Database | SQLite + aiosqlite |
| Image Processing | Pillow |
| Clustering | HDBSCAN + scikit-learn |
| Frontend | Tailwind CSS CDN + Vanilla JS |
| Maps | Leaflet.js (CDN) |

---

## License

MIT — free for personal and commercial use.
