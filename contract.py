"""The published response contract.

The endpoint used to declare ``summary: Dict[str, Any]``, which made the schema
meaningless: FastAPI served an OpenAPI document that said nothing about ``dem``,
``ndvi``, ``landcover`` or ``rainfall``, and the frontend carried twelve
hand-written TypeScript interfaces that had to match those dicts with nothing
asserting it. That is how a duplicated literal drifted and shipped a stale limit
to production.

Two things live here, and the second is the point of the first.

**A declared schema.** ``/openapi.json`` is now a real contract a partner or a
client generator can use, and a test asserts a served response conforms to it.

**Epistemic status on every figure.** A number without a stated kind is an
assertion pretending to be a measurement. The distinction matters most for rainfall,
which is a *reanalysis* — a model output assimilating observations — and not a
gauge reading, even though it arrives looking like any other number. Terrain and
land cover are observed products; an index derived from them is derived. Where a
source cannot be verified, ``unconfirmed`` says so instead of the value being
quietly absent.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

# What kind of thing a number is. Deliberately few, because a taxonomy nobody
# applies is worse than none.
#
#   observed   a measurement of the surface itself
#   derived    computed from observed values
#   modelled   produced by a model that assimilates data, such as a reanalysis
#   unconfirmed the source could not be verified, so the value is not claimed
EvidenceStatus = Literal["observed", "derived", "modelled", "unconfirmed"]

# What a module did. The success case belongs in the type: a contract that omits
# it is a contract that will be violated by the first successful response, which
# is exactly what happened when this landed.
UnavailableReason = Literal[
    "ok",
    "not_requested",
    "not_computed",
    "area_exceeded",
    "no_valid_pixels",
    "unavailable",
    "skipped",
    "error",
    "busy",
]


class ModuleEvidence(BaseModel):
    """How a figure came to exist, attached to the figure itself."""

    status: EvidenceStatus
    product: Optional[str] = None
    source: Optional[str] = None
    method: Optional[str] = None
    note: Optional[str] = None
    version: Optional[str] = None
    doi: Optional[str] = None
    license: Optional[str] = None
    licence: Optional[str] = None
    license_url: Optional[str] = None
    attribution: Optional[str] = None
    reference_period: Optional[Dict[str, Any]] = None
    retrieved: Optional[str] = None
    caveats: Optional[List[str]] = None


class DemResult(BaseModel):
    status: UnavailableReason = "ok"
    mean: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    std: Optional[float] = None
    p05: Optional[float] = None
    p95: Optional[float] = None
    min_is_outlier: Optional[bool] = None
    max_is_outlier: Optional[bool] = None
    zero_pixels_excluded: Optional[int] = None
    zero_fraction: Optional[float] = None
    elevation_range_m: Optional[float] = None
    robust_range_m: Optional[float] = None
    terrain_range_basis: Optional[str] = None
    terrain_type: Optional[str] = None
    valid_pixel_count: Optional[int] = None
    valid_pixel_fraction: Optional[float] = None
    # Signed COG hrefs for spatial overlays, not data URLs.
    tiles: Optional[List[str]] = None
    terrain: Optional[Dict[str, Any]] = None
    hart: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    evidence: ModuleEvidence


class LandcoverResult(BaseModel):
    status: UnavailableReason = "ok"
    classes: Dict[str, float] = Field(default_factory=dict)
    dominant_class: Optional[str] = None
    dominant_percentage: Optional[float] = None
    valid_pixel_count: Optional[int] = None
    valid_pixel_fraction: Optional[float] = None
    year: Optional[int] = None
    window: Optional[Dict[str, Optional[str]]] = None
    source_collection: Optional[str] = None
    resolution_m: Optional[float] = None
    applied_resolution_m: Optional[float] = None
    tiles: Optional[List[str]] = None
    donut: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    evidence: ModuleEvidence


class SensorProvenance(BaseModel):
    id: Optional[str] = None
    label: Optional[str] = None
    collection: Optional[str] = None
    native_resolution_m: Optional[int] = None
    archive_start: Optional[str] = None
    ndvi: Optional[str] = None
    cloud_mask: Optional[str] = None
    scale: Optional[float] = None
    offset: Optional[float] = None
    revisit_days: Optional[int] = None
    mask_authoritative: Optional[bool] = None


class VegetationResult(BaseModel):
    status: UnavailableReason = "ok"
    mean: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    std: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    scene_count: Optional[int] = None
    scenes_examined: Optional[int] = None
    valid_pixel_count: Optional[int] = None
    valid_pixel_fraction: Optional[float] = None
    resolution_m: Optional[int] = None
    method: Optional[str] = None
    sensor: Optional[SensorProvenance] = None
    sensor_reason: Optional[str] = None
    window: Optional[Dict[str, Optional[str]]] = None
    scene_ids: List[str] = Field(default_factory=list)
    scene_dates: List[str] = Field(default_factory=list)
    tile_path: Optional[str] = None
    sync_key: Optional[str] = None
    warning: Optional[str] = None
    error: Optional[str] = None
    evidence: ModuleEvidence


class RainfallMonth(BaseModel):
    month: str
    precip_mm: float
    normal_mm: Optional[float] = None
    anomaly_mm: Optional[float] = None
    anomaly_pct: Optional[float] = None
    suspect: Optional[str] = None
    data_status: Optional[str] = None


class RainfallClimatology(BaseModel):
    standard: Optional[str] = None
    source: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    annual_mean_mm: Optional[float] = None
    monthly_mean_mm: Dict[str, float] = Field(default_factory=dict)


class RainfallResult(BaseModel):
    status: UnavailableReason = "not_computed"
    reason: Optional[str] = None
    message: Optional[str] = None
    label: Optional[str] = None
    cache_key: Optional[str] = None
    grid_cells: Optional[int] = None
    resolution_km: Optional[float] = None
    window: Optional[Dict[str, str]] = None
    climatology: Optional[RainfallClimatology] = None
    series: List[RainfallMonth] = Field(default_factory=list)
    summary: Optional[Dict[str, Any]] = None
    suspect_months: List[str] = Field(default_factory=list)
    product: Optional[str] = None
    requested_product: Optional[str] = None
    source: Optional[str] = None
    version: Optional[str] = None
    doi: Optional[str] = None
    citation: Optional[str] = None
    attribution: Optional[str] = None
    license: Optional[str] = None
    licence: Optional[str] = None
    license_url: Optional[str] = None
    reference_period: Optional[Dict[str, Any]] = None
    retrieved: Optional[str] = None
    resolution_degrees: Optional[float] = None
    bbox: Optional[List[float]] = None
    unreadable_months: List[str] = Field(default_factory=list)
    incomplete_months: Dict[str, Any] = Field(default_factory=dict)
    preliminary_months: List[str] = Field(default_factory=list)
    final_through: Optional[str] = None
    preliminary_through: Optional[str] = None
    fallback: Optional[Dict[str, Any]] = None
    coverage: Optional[Dict[str, Any]] = None
    # Set when the request path queued the offline series because this read
    # could only return not_computed. Declared so the queueing is visible to
    # the caller instead of being stripped by this model.
    queued: Optional[Dict[str, Any]] = None
    evidence: ModuleEvidence


class AnalysisMetadata(BaseModel):
    # True polygon geodesic area: the one area figure used for display and
    # evidence everywhere. bbox_area_km2 is the rectangle used only for read limits.
    area_km2: Optional[float] = None
    bbox_area_km2: Optional[float] = None
    # The box itself, so a client can ask a boundary service what this outline
    # sits inside without measuring it a second time. Declared here because the
    # response is typed and Pydantic drops fields the model does not declare --
    # so adding it to the payload alone put it nowhere.
    bbox: Optional[List[float]] = None
    datasets: List[str] = Field(default_factory=list)
    app_version: Optional[str] = None
    mode: str = "synchronous"
    # The resolution actually used, which for a large area is not the native one.
    applied_resolution_m: Optional[Dict[str, int]] = None
    # A short-lived key for the stored outline. A detailed MultiPolygon cannot
    # travel in a tile query string -- nginx and Cloudflare cap request URIs
    # below the size of 1,600 vertices -- so map layers carry this key instead.
    area_key: Optional[str] = None


class AdminContext(BaseModel):
    # The administrative chain the outline sits in, from the boundary service:
    # country, then region (ADM1), then district (ADM2). A country name alone
    # names a continent-sized unit; the levels under it name the place.
    country: Optional[str] = None
    admin1: Optional[str] = None
    admin2: Optional[str] = None


class ContextSummary(BaseModel):
    dem: Optional[DemResult] = None
    landcover: Optional[LandcoverResult] = None
    landcover_history: Optional[Dict[str, Any]] = None
    ndvi: Optional[VegetationResult] = None
    rainfall: Optional[RainfallResult] = None
    country: Optional[str] = None
    admin: Optional[AdminContext] = None
    scene_dates: Dict[str, str] = Field(default_factory=dict)
    scene_ids: Dict[str, str] = Field(default_factory=dict)
    analysis: Optional[AnalysisMetadata] = None
    # A uniform list of measure dicts, each with value/units/evidence/extent.
    # Built via measure.Measure.descripe(); see measure.py docstring. Absent when
    # no dynamic measures were produced.
    measures: Optional[List[Dict[str, Any]]] = None
    # Server-side confidence rows + verdict (main._confidence). Declared for
    # the same reason bbox is: undeclared fields are dropped by Pydantic, and
    # API/partner consumers were receiving no confidence at all.
    confidence: Optional[Dict[str, Any]] = None
    applied_resolution_m: Optional[Dict[str, Any]] = None
    # Anything a reader should know before relying on the numbers above: a module
    # that was skipped and why, a repaired boundary, months worth a second look,
    # or a source that stops short of today.
    caveats: List[str] = Field(default_factory=list)


class ContextResponse(BaseModel):
    summary: ContextSummary


class EnrichPoint(BaseModel):
    """One field observation: a point, a time, and an optional id."""

    id: Optional[str] = None
    lon: float
    lat: float
    timestamp: Optional[str] = None


class EnrichRequest(BaseModel):
    """Observations plus the AOI evidence needed to enrich them.

    The tiles are the signed COGs the analysis already produced; the NDVI mean,
    dominant land-cover class and rainfall series are the AOI-level context.
    `ndvi_cache_key`/`ndvi_sync_key` let the server resolve the NDVI COG so each
    observation gets its own value instead of the AOI mean.
    """

    observations: List[EnrichPoint]
    dem_tiles: List[str] = Field(default_factory=list)
    landcover_tiles: List[str] = Field(default_factory=list)
    ndvi_mean: Optional[float] = None
    ndvi_cache_key: Optional[str] = None
    ndvi_sync_key: Optional[str] = None
    landcover_dominant: Optional[str] = None
    rainfall_series: List[Dict[str, Any]] = Field(default_factory=list)
    bbox: Optional[List[float]] = None


class EnrichedRecord(BaseModel):
    """An observation joined to the evidence, with the flags that qualify it."""

    id: Optional[str] = None
    lon: float
    lat: float
    timestamp: Optional[str] = None
    ndvi: Optional[float] = None
    landcover: Optional[str] = None
    landcover_code: Optional[int] = None
    rainfall_mm: Optional[float] = None
    elevation_m: Optional[float] = None
    flags: List[str] = Field(default_factory=list)


class EnrichResponse(BaseModel):
    records: List[EnrichedRecord]
    sampled: int
    point_samples: int


class ProjectRecords(BaseModel):
    """The enriched observations and the AOI summary saved with a project."""

    records: List[EnrichedRecord] = Field(default_factory=list)
    snapshot: Optional[Dict[str, Any]] = None


class Observation(BaseModel):
    """The connector-independent shape every source is normalised into."""

    id: Optional[str] = None
    lon: float
    lat: float
    timestamp: Optional[str] = None
    observer: Optional[str] = None
    type: Optional[str] = None
    attributes: Dict[str, Any] = Field(default_factory=dict)


class Connector(BaseModel):
    kind: str
    name: str
    config: Dict[str, Any] = Field(default_factory=dict)


class ProjectCreate(BaseModel):
    """A saved pipeline configuration: one AOI, one window, N connectors.

    The project type selects the view (dMRV evidence, conservancy rangeland,
    cooperative production, or custom); it does not fork the pipeline.
    """

    name: str
    type: str = "custom"
    geojson: Dict[str, Any]
    bbox_area_km2: Optional[float] = None
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    datasets: List[str] = Field(default_factory=lambda: ["dem", "landcover", "ndvi", "rainfall"])
    connectors: List[Connector] = Field(default_factory=list)


class Project(ProjectCreate):
    id: str
    created_at: str
    updated_at: str
    # The organisation that owns this project. Absent on legacy/demo projects
    # that predate workspace scoping; those remain readable by their opaque id
    # as capability URLs but are not writable without the admin key.
    org_id: Optional[str] = None
    cache_key: Optional[str] = None
    field_file_name: Optional[str] = None
    records: List[Dict[str, Any]] = Field(default_factory=list)
    snapshot: Optional[Dict[str, Any]] = None


class ProjectSummary(BaseModel):
    id: str
    name: str
    type: str
    created_at: str
    connectors: int


class IngestResponse(BaseModel):
    project_id: str
    connector: str
    observations: List[Observation]
    errors: List[str]
