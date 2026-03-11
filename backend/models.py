"""
Pydantic models for API request/response schemas.
"""
from datetime import datetime
from typing import Optional
from pydantic import BaseModel


# ─── Photo ───────────────────────────────────────────────────────────────────

class PhotoBase(BaseModel):
    id: int
    filename: str
    width: Optional[int] = None
    height: Optional[int] = None
    format: Optional[str] = None
    file_size: Optional[int] = None
    caption: Optional[str] = None
    taken_at: Optional[datetime] = None
    lat: Optional[float] = None
    lon: Optional[float] = None
    camera: Optional[str] = None
    cluster_id: Optional[int] = None
    is_duplicate: bool = False


class PhotoSummary(PhotoBase):
    """Lightweight response for gallery grids."""
    thumbnail_url: str
    full_url: str


class PhotoDetail(PhotoBase):
    """Full response with all metadata."""
    path: str
    thumbnail_url: str
    full_url: str
    orientation: int = 1
    embedding_index: Optional[int] = None
    duplicate_of: Optional[int] = None
    indexed_at: Optional[datetime] = None
    faces: list["FaceSummary"] = []


# ─── Search ──────────────────────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str
    limit: int = 20
    offset: int = 0


class SearchResult(BaseModel):
    photos: list[PhotoSummary]
    total: int
    query: str
    search_ms: float


# ─── Similar ─────────────────────────────────────────────────────────────────

class SimilarResult(BaseModel):
    photos: list[PhotoSummary]
    photo_id: int


# ─── Timeline ────────────────────────────────────────────────────────────────

class TimelineDay(BaseModel):
    date: str
    count: int
    photos: list[PhotoSummary]


class TimelineMonth(BaseModel):
    year: int
    month: int
    label: str
    count: int
    days: list[TimelineDay]


class TimelineResponse(BaseModel):
    months: list[TimelineMonth]


# ─── People / Faces ──────────────────────────────────────────────────────────

class FaceSummary(BaseModel):
    id: int
    cluster_id: Optional[int] = None
    bbox_x: float
    bbox_y: float
    bbox_w: float
    bbox_h: float
    confidence: Optional[float] = None
    face_path: Optional[str] = None


class PersonSummary(BaseModel):
    id: int
    name: Optional[str] = None
    count: int
    cover_face_url: Optional[str] = None


class PersonDetail(PersonSummary):
    photos: list[PhotoSummary]


class RenamePersonRequest(BaseModel):
    name: str


# ─── Albums ──────────────────────────────────────────────────────────────────

class AlbumSummary(BaseModel):
    id: int
    name: str
    album_type: str
    count: int
    cover_url: Optional[str] = None
    created_at: Optional[datetime] = None


class AlbumDetail(AlbumSummary):
    photos: list[PhotoSummary]


class CreateAlbumRequest(BaseModel):
    name: str
    photo_ids: list[int] = []


# ─── Clusters ────────────────────────────────────────────────────────────────

class ClusterSummary(BaseModel):
    id: int
    name: Optional[str] = None
    count: int
    cover_url: Optional[str] = None


# ─── Duplicates ──────────────────────────────────────────────────────────────

class DuplicateGroup(BaseModel):
    original_id: int
    original_url: str
    duplicates: list[PhotoSummary]


# ─── Map ─────────────────────────────────────────────────────────────────────

class MapPhoto(BaseModel):
    id: int
    lat: float
    lon: float
    thumbnail_url: str
    taken_at: Optional[datetime] = None


# ─── Stats ───────────────────────────────────────────────────────────────────

class SystemStats(BaseModel):
    total_photos: int
    indexed_photos: int
    total_faces: int
    total_people: int
    total_albums: int
    total_clusters: int
    duplicates_found: int
    photos_with_gps: int
    photos_with_captions: int
    db_size_mb: float
    index_size_mb: float


# ─── Indexing ────────────────────────────────────────────────────────────────

class IndexRequest(BaseModel):
    photos_dir: Optional[str] = None   # override default dir
    force_reindex: bool = False


class IndexStatus(BaseModel):
    job_id: int
    status: str
    total: int
    processed: int
    progress_pct: float
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    error_msg: Optional[str] = None


# ─── Pagination ──────────────────────────────────────────────────────────────

class PaginatedPhotos(BaseModel):
    photos: list[PhotoSummary]
    total: int
    offset: int
    limit: int


PhotoDetail.model_rebuild()
