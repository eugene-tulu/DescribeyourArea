# --------------------------------------------------
# IMPORTS
# --------------------------------------------------
from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Dict, Any, Optional
import rasterio as rio
from rasterio.enums import Resampling
from rasterio.mask import mask
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.warp import reproject
from rasterio.windows import Window, transform as window_transform
import numpy as np
import base64
import planetary_computer
import datetime
import threading
import time
from collections import Counter, OrderedDict
import hashlib
import pystac_client
import asyncio
import json
from fastapi.middleware.cors import CORSMiddleware
import functools
import ipaddress
import math
import re
import secrets
import os
import jobs
import registry
import sensors
import measure
import enrich
import pmtiles_cache
import projects
import connectors
from dotenv import load_dotenv
import sys
import warnings
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union
from affine import Affine
from pyproj import CRS, Geod, Transformer
import logging

from contract import (  # noqa: F401
    Connector,
    ContextResponse,
    EnrichRequest,
    EnrichResponse,
    Project,
    ProjectCreate,
    ProjectSummary,
    ProjectRecords,
    IngestResponse,
)
from sensors import (  # noqa: F401 - NDVI_MIN_PLAUSIBLE and SCL_REJECTED are re-exported
    DEFAULT_SENSOR,
    cloud_mask,
    plausible,
    MODIS,
    MODIS_MIN_AREA_KM2,
    NDVI_MIN_PLAUSIBLE,
    SCL_REJECTED,
    SENSORS,
    Sensor,
    get_sensor,
    select_sensor,
)
import requests

import usage


# Addresses that can be a trusted proxy in front of this service. Enumerated
# rather than derived from ipaddress.is_private, which also reports the
# documentation ranges (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24) as private
# and would make a documentation address look like a proxy.
_PROXY_NETWORKS = tuple(
    ipaddress.ip_network(cidr) for cidr in (
        "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16",
        "::1/128", "fc00::/7", "fe80::/10",
    )
)


def _is_trusted_proxy(address: Optional[str]) -> bool:
    """True when an address can only be our own loopback-bound Nginx."""
    if not address or address in {"localhost", "backend", "gateway"}:
        return True if address in {"localhost", "backend", "gateway"} else False
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        return False
    return any(parsed in network for network in _PROXY_NETWORKS)


# --------------------------------------------------
# ENVIRONMENT
# --------------------------------------------------
# Loading .env is right in production and wrong under test: a developer's own
# bucket and keys would silently enter the test process, so an assertion about a
# cache miss could be satisfied by a live remote, and a run would touch real
# storage. The test package sets this before importing the app.
if os.getenv("GEOCONTEXT_NO_DOTENV", "") != "1":
    load_dotenv()


def _env_bool(name: str, default: bool = False) -> bool:
    """Read a boolean environment variable, treating "unset" and "false" clearly."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    """Read a positive integer setting without making a bad env value fatal."""
    try:
        return max(minimum, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    """Read a bounded float setting without making a bad env value fatal."""
    try:
        return max(minimum, float(os.getenv(name, str(default))))
    except ValueError:
        return default


# These caps keep synchronous browser requests predictable. A durable worker and
# queue are required before offering larger, asynchronous study areas.
#
# Derivation (measured against Planetary Computer, 2026-09-26, one vCPU box, peak
# RSS delta per request for a fresh process at the stated bounding-box area):
#
#   cop-dem-glo-30 30m  10 km2 17 MB   100 km2 18 MB   1,000 km2 31 MB   5,500 km2 69 MB
#   io-lulc-annual-v02 10 m     10 km2 21 MB   100 km2 42 MB   1,000 km2 235 MB  5,500 km2 1,205 MB
#   sentinel-2 20 m     2 km2 402 MB   100 km2 453 MB  (400 km2 exceeds the 75 s budget)
#
# Only io-lulc-annual-v02 has a genuinely area-driven memory curve, and NDVI is bounded by
# time rather than area: its 372 MB floor is dask/odc-stac framework overhead, not
# pixels, so 100 km2 costs 16% more than 2 km2. The single synchronous cap is
# therefore set at the largest area where all three modules finish comfortably
# inside the raster (30 s) and NDVI (75 s) budgets rather than at an arbitrary
# round number.
# ---------------------------------------------------------------------------
# Resource limits. Each of these guards a specific failure with a measured cost;
# nothing here is a style preference. A limit is a claim that exceeding it is
# worse than refusing the request.
# ---------------------------------------------------------------------------

# Payload size, on every path. This is the only limit that defends against a
# hostile body, and the only one that bounds parse memory: the largest legitimate
# study area measured is a 1,358 KB NRT conservancy, and 4 MB leaves headroom
# while still being trivially cheap to parse. Nginx's client_max_body_size is set
# to the same value, because a proxy that admits less than the application
# accepts just moves the rejection somewhere less explicable.
MAX_GEOJSON_BYTES = _env_int("MAX_GEOJSON_BYTES", 4_000_000)

# Vertices, on paths that actually iterate them. A 61,035-vertex conservancy
# costs real time to mask and clip per request. A cache lookup parses and hashes
# without iterating, so it is exempt: pass max_vertices=None.
MAX_AOI_VERTICES = _env_int("MAX_AOI_VERTICES", 10_000)
# A lookup parses and hashes geometry instead of reading pixels, so it gets a
# much higher cap than the synchronous analysis path -- but still a cap, because
# an unbounded polygon is an unbounded parse and hash.
MAX_LOOKUP_VERTICES = _env_int("MAX_LOOKUP_VERTICES", 200_000)
# /context reads one small artefact per name. The list is finite and small, so a
# repeated name must be collapsed and the count bounded rather than turning a
# single request into thousands of file reads.
MAX_CONTEXT_INDICATORS = _env_int("MAX_CONTEXT_INDICATORS", 16)
# One compare request is a table, not a country. Twenty areas is the documented
# use; fifty leaves room for a district roll-up without letting a single POST
# turn into thousands of resolver calls and raster plans.
MAX_COMPARE_AREAS = _env_int("MAX_COMPARE_AREAS", 50)

# Area budgets, in square kilometres of *bounding box* rather than polygon area,
# so an irregular outline is penalised by its own rectangle. Derived from
# measurement; see README "Measured limits" and the reasoning above each value.
#
# One synchronous cap covers DEM and vegetation, and io-lulc-annual-v02 gets a larger one
# because it is the only product whose memory genuinely grows with area.
#
# This used to read "DEM is flat to 5,500 km2 (69 MB) ... so one synchronous cap
# covers both", which argued for a 5,500 km2 cap while the line beneath it set
# 100. The measurement is right and the inference was not: the cap is a
# *whole-request* budget set by the most expensive product in the request, not a
# per-product memory claim. DEM could be read at 5,500 km2 today and is refused at
# 100 anyway, because the request may also have asked for land cover.
MAX_SYNC_BBOX_KM2 = _env_float("MAX_SYNC_BBOX_KM2", 100.0)
# 1,000 km2 measures 235 MB; 5,500 km2 measures 1,205 MB and would starve the
# vegetation path inside a 1.8 GB container.
MAX_LANDCOVER_BBOX_KM2 = _env_float("MAX_LANDCOVER_BBOX_KM2", 1000.0)

# A study area can straddle many source tiles; bound the fan-out so a pathological
# bounding box cannot issue an unbounded number of COG opens.
MAX_SOURCE_TILES = _env_int("MAX_SOURCE_TILES", 64)

# ---------------------------------------------------------------------------
# Timeouts. Not limits on input; they are how long a caller waits, and how long
# the concurrency guard is held once the work is decided.
# ---------------------------------------------------------------------------

# Neither memory nor CPU is the binding constraint; remote read latency is. The
# global guard is generous, while the vegetation path gets a second, tighter guard
# because it is the only one whose latency degrades. Aggregate throughput still
# improves with concurrency, so this trades user-facing latency for throughput
# rather than being free.
MAX_CONCURRENT_ANALYSES = _env_int("MAX_CONCURRENT_ANALYSES", 8)
MAX_CONCURRENT_NDVI = _env_int("MAX_CONCURRENT_NDVI", 3)
# A caller that cannot enter the global guard is told the service is busy. The
# vegetation guard is proportionally slower, so waiting longer is reasonable
# there; on exhaustion the rest of the analysis still returns with vegetation
# marked unavailable.
ANALYSIS_ACQUIRE_SECONDS = _env_float("ANALYSIS_ACQUIRE_SECONDS", 2.0, minimum=0.0)
NDVI_ACQUIRE_SECONDS = _env_float("NDVI_ACQUIRE_SECONDS", 20.0, minimum=0.0)
# How long a finishing request waits for a timed-out thread before releasing the
# guard. Beyond this the guard is released regardless, because holding it
# indefinitely would wedge the service.
ANALYSIS_DRAIN_SECONDS = _env_float("ANALYSIS_DRAIN_SECONDS", 20.0, minimum=0.0)
# ---------------------------------------------------------------------------
# Product defaults. These are choices, not guards: exceeding them would not break
# anything, it would only make the result worse. They are here rather than
# scattered so it is clear which numbers are limits and which are knobs.
# ---------------------------------------------------------------------------

# Scenes averaged into a median composite. Four is a quality choice balancing a
# longer window against cloud; the cost of more is latency, not failure.
MAX_PC_SCENES = _env_int("MAX_PC_SCENES", 4)

# Enforced timeouts, named so /version publishes the same numbers the request
# path uses. They were inline literals at their three call sites, which meant
# the only way to publish them honestly was to publish nothing.
NDVI_TIMEOUT_SECONDS = _env_float("NDVI_TIMEOUT_SECONDS", 75.0, minimum=0.0)
RASTER_TIMEOUT_SECONDS = _env_float("RASTER_TIMEOUT_SECONDS", 90.0, minimum=0.0)
ASSET_SEARCH_SECONDS = _env_float("ASSET_SEARCH_SECONDS", 30.0, minimum=0.0)
# Grid CRS for the vegetation composite. EPSG:6933 is equal-area in metres, so a
# pixel is the same area everywhere. Valid to about 86 degrees latitude, so polar
# areas fall back to a local UTM zone.
NDVI_TARGET_EPSG = _env_int("NDVI_TARGET_EPSG", 6933)
# Best-effort in-process execution of a submitted rainfall job. The job record is
# durable regardless, so setting this to 0 and relying on the runner is a
# supported deployment, not a degraded one.
RAINFALL_AUTORUN = _env_bool("RAINFALL_AUTORUN", True)
_RAINFALL_TASKS: set = set()
_RAINFALL_SPAWN_LOCK = threading.Lock()
_RAINFALL_SPAWN_ACTIVE = False

ANALYSIS_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_ANALYSES)
NDVI_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_NDVI)
WGS84_GEOD = Geod(ellps="WGS84")


class _InFlightWork:
    """Count background thread work so the concurrency guard outlives timeouts.

    ``asyncio.wait_for`` cancels the *await*, not the thread, so releasing the
    semaphore on the way out would let a timed-out analysis keep occupying a
    thread, memory, and bandwidth while a new request starts.
    """

    def __init__(self) -> None:
        self._count = 0
        self._idle = asyncio.Event()
        self._idle.set()

    def enter(self) -> None:
        self._count += 1
        self._idle.clear()

    def exit(self) -> None:
        self._count = max(0, self._count - 1)
        if self._count == 0:
            self._idle.set()

    @property
    def count(self) -> int:
        return self._count

    async def drain(self, timeout: float) -> None:
        """Best-effort wait for outstanding work so the guard covers its runtime."""
        if self._count == 0:
            return
        try:
            await asyncio.wait_for(self._idle.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass


INFLIGHT = _InFlightWork()


async def run_blocking(func, *args, **kwargs):
    """Run ``func`` in a thread while keeping it counted past a cancelled await."""
    task = asyncio.ensure_future(
        asyncio.get_running_loop().run_in_executor(None, functools.partial(func, *args, **kwargs))
    )
    INFLIGHT.enter()
    task.add_done_callback(lambda _: INFLIGHT.exit())
    return await asyncio.shield(task)

# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------
app = FastAPI(title="GeoContext Generator API")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("geocontextualize")

# Explicit origins are required because the API permits credentialed requests.
# Production uses same-origin /api behind Nginx, but this also supports local dev.
origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Session cookies. The token used to live in localStorage, where any XSS could
# read it and a stolen token stayed valid for thirty days. The cookie is
# HttpOnly, Secure and SameSite=Strict, so script cannot read it and a
# cross-site form cannot send it. Bearer tokens remain supported for API keys
# and for clients that already hold one; the cookie is an additional path, not
# a replacement for the header on the API.
SESSION_COOKIE = "geocontext_session"
SESSION_MAX_AGE = 30 * 24 * 60 * 60


def _cookie_secure() -> bool:
    return (os.getenv("GEOCONTEXT_INSECURE_COOKIES", "").strip().lower()
            not in {"1", "true", "yes", "on"})


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        SESSION_COOKIE, token, max_age=SESSION_MAX_AGE, path="/",
        httponly=True, secure=_cookie_secure(), samesite="strict",
    )


@app.middleware("http")
async def lift_session_cookie(request: Request, call_next):
    """Let the existing bearer plumbing see a cookie session.

    Every workspace route already reads an Authorization header through
    ``_bearer``. Promoting the HttpOnly cookie to that header here keeps one
    authorisation path and means no route can forget to check the cookie.
    """
    if not request.headers.get("authorization"):
        token = request.cookies.get(SESSION_COOKIE)
        if token:
            request.scope["headers"] = list(request.scope["headers"]) + [
                (b"authorization", f"Bearer {token}".encode())
            ]
    return await call_next(request)

# CRITICAL FIX: Strip whitespace from STAC URL
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1    ".strip()

# Single source of truth: /health and /version previously each hard-coded this
# and had already drifted apart (1.2.0 vs 1.3.0).
APP_VERSION = "1.23.0"


@app.middleware("http")
async def limit_analysis_concurrency(request: Request, call_next):
    """Bound costly STAC/raster work before it reaches shared public services."""
    if request.url.path != "/generate-context":
        return await call_next(request)

    try:
        await asyncio.wait_for(ANALYSIS_SEMAPHORE.acquire(), timeout=ANALYSIS_ACQUIRE_SECONDS)
    except asyncio.TimeoutError:
        return JSONResponse(
            status_code=429,
            content={"detail": "Analysis capacity is busy. Please retry shortly."},
        )

    try:
        return await call_next(request)
    finally:
        # A timed-out analysis leaves its thread running; hold the guard until that
        # work actually drains so the next request does not stack on top of it.
        await INFLIGHT.drain(timeout=ANALYSIS_DRAIN_SECONDS)
        ANALYSIS_SEMAPHORE.release()

# --------------------------------------------------
# SCHEMAS
# --------------------------------------------------
class GeoJSONRequest(BaseModel):
    geojson: dict
    # Which precipitation product produced the rainfall measure. It travels with
    # the request so the live preview serves the product the reader chose rather
    # than silently answering with ERA5. Matches SubmitRequest.product.
    product: str = "rainfall"
    # The land-cover year to read. `None` resolves to the latest published year
    # and the year is echoed in the result, so the reader knows which one.
    landcover_year: Optional[int] = None

class RainfallLookupRequest(BaseModel):
    """Identify a study area, by geometry or by the key it hashes to."""
    geojson: Optional[Dict[str, Any]] = None
    cache_key: Optional[str] = None
    indicator: str = "rainfall"


class SubmitRequest(RainfallLookupRequest):
    """A submission may name which indicator, and which product for it."""
    indicator: str = "rainfall"
    # Two products now provide precipitation_total, so which one is part of what
    # was asked for. It travels with the job: a request that chooses CHIRPS and a
    # worker that computes ERA5 would answer a different question from the one
    # queued, and the reader would have no way to tell.
    product: str = "rainfall"
    # Land-cover year for landcover submissions. `None` resolves to the latest
    # published year at compute time and is stamped on the artefact.
    landcover_year: Optional[int] = None


# The published response contract lives in contract.py. It used to be
# Dict[str, Any], which made /openapi.json say nothing useful and left the
# frontend's hand-written interfaces with nothing keeping them in step.

# --------------------------------------------------
# LEGIC: PC LANDCOVER -- keep the old dict as a disappearing alias for tests
# LEGIC: The Esri/Impact Observatory 9-class vocabulary lives in registry.py:
# `LULC_CLASS_LABELS`. The old ESA-WorldCover table is kept here for any
# pending test imports; it must not label io-lulc-annual-v02.
ESA_WORLDCOVER_CLASSES = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up areas",
    60: "Bare or sparse vegetation",
    70: "Snow and ice",
    80: "Permanent water bodies",
    90: "Herbaceous wetlands",
    95: "Mangroves",
    100: "Moss and lichen",
}

IO_LULC_9_CLASSES: Dict[int, str] = {
    1: "Water",
    2: "Trees",
    4: "Flooded Vegetation",
    5: "Crops",
    7: "Built Area",
    8: "Bare Ground",
    9: "Snow/Ice",
    10: "Clouds",
    11: "Rangeland",
}

def label_landcover(percentages: Dict[str, float]) -> Dict[str, float]:
    return {
        IO_LULC_9_CLASSES.get(int(code), f"Unknown ({code})"): pct
        for code, pct in percentages.items()
    }

# --------------------------------------------------
# AOI ADMISSION AND GEOMETRY HELPERS
# --------------------------------------------------
def _position_count(coordinates: Any) -> int:
    """Count GeoJSON positions without assuming Polygon nesting depth."""
    if not isinstance(coordinates, (list, tuple)):
        return 0
    if coordinates and all(isinstance(value, (int, float)) for value in coordinates):
        return 1
    return sum(_position_count(value) for value in coordinates)


def _polygon_geometry(value: Any) -> tuple:
    """Return ``(geometry, repair_reason)``, or raise a client error.

    ``repair_reason`` is None when the geometry was already valid. It is returned
    rather than recorded globally so the caller can report it against this request
    only, with no shared state to leak between them.
    """
    if not isinstance(value, dict):
        raise HTTPException(status_code=400, detail="Each GeoJSON feature must be an object")

    geometry = value.get("geometry") if value.get("type") == "Feature" else value
    if not isinstance(geometry, dict):
        raise HTTPException(status_code=400, detail="GeoJSON feature is missing a geometry")
    if geometry.get("type") not in {"Polygon", "MultiPolygon"}:
        raise HTTPException(
            status_code=400,
            detail="Only Polygon and MultiPolygon study areas are supported",
        )

    try:
        geom = shape(geometry)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid GeoJSON geometry") from exc

    if geom.is_empty:
        raise HTTPException(status_code=400, detail="Study-area geometry is empty or invalid")
    reason = None
    if not geom.is_valid:
        # A ring self-intersection is a defect in someone else's file, not a reason
        # to refuse a whole conservancy. The repair is reported rather than silent.
        repaired, reason = repair_geometry(geometry)
        if reason is None:
            raise HTTPException(status_code=400, detail="Study-area geometry is empty or invalid")
        try:
            geom = shape(repaired)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Study-area geometry is empty or invalid") from exc
        if geom.is_empty or not geom.is_valid:
            raise HTTPException(status_code=400, detail="Study-area geometry is empty or invalid")
    return geom, reason


def repair_geometry(geometry: dict) -> tuple[dict, Optional[str]]:
    """Repair a self-intersecting polygon, reporting whether it was needed.

    Real-world conservation boundaries carry ring self-intersections often enough
    to matter: two of the 21 published NRT conservancies have them, and refusing
    those outright loses a whole area because of a defect in someone else's file.
    The repair is reported rather than silent, and lives in one place so the
    precompute path and the lookup path produce the same hash.
    """
    from shapely.validation import make_valid

    try:
        candidate = shape(geometry)
    except Exception:
        return geometry, None
    if candidate.is_valid and not candidate.is_empty:
        return geometry, None
    try:
        fixed = make_valid(candidate)
    except Exception:
        return geometry, None
    fixed = fixed if fixed.geom_type in {"Polygon", "MultiPolygon"} else (
        largest_polygon(fixed) if fixed.geom_type == "GeometryCollection" else None
    )
    if fixed is None or fixed.is_empty or fixed.area <= 0:
        return geometry, None
    # A self-intersecting ring has no meaningful signed area, so the comparison
    # below is skipped for exactly the bow-tie case it was written for. That is
    # deliberate: the repair is the only way such a geometry becomes usable, and a
    # genuine geometry problem will fail the is_valid check on the result instead.
    original_area = candidate.area
    if original_area > 0 and not 0.5 <= fixed.area / original_area <= 1.5:
        return geometry, None  # too different to be a self-intersection artefact
    reason = "self-intersecting rings repaired"
    return mapping(fixed), reason


def largest_polygon(collection):
    polygons = [g for g in collection.geoms if g.geom_type in {"Polygon", "MultiPolygon"}]
    if not polygons:
        return None
    return max(polygons, key=lambda g: g.area)


def _raw_position_count(value: Any) -> int:
    """Count coordinate positions in the payload as sent.

    The expensive part of admission is ``make_valid`` and ``unary_union``. The
    old order ran both before it knew how many vertices it had, so a small
    self-intersecting star could spend seconds in GEOS and an 8,000-vertex one
    nearly a minute. This walks only the coordinate arrays and is cheap.
    """
    if isinstance(value, dict):
        # Sum every coordinate-bearing member rather than returning on the first.
        # A FeatureCollection with a decoy top-level ``coordinates`` used to
        # count only the decoy and send its actual features into GEOS uncapped.
        total = 0
        if "coordinates" in value:
            total += _position_count(value.get("coordinates"))
        for key in ("geometry", "features", "geometries"):
            child = value.get(key)
            if isinstance(child, list):
                total += sum(_raw_position_count(item) for item in child)
            elif isinstance(child, dict):
                total += _raw_position_count(child)
        return total
    if isinstance(value, list):
        return sum(_raw_position_count(item) for item in value)
    return 0


def canonicalize_geojson(
    geojson: dict,
    *,
    max_bytes: int = MAX_GEOJSON_BYTES,
    max_vertices: Optional[int] = MAX_AOI_VERTICES,
) -> dict:
    """Canonicalize supported GeoJSON into one Feature for every raster call.

    FeatureCollections are unioned rather than silently discarding all but the
    first polygon. This also lets uploaded MultiPolygons follow the same path
    as shapes drawn in the browser.
    """
    if not isinstance(geojson, dict):
        raise HTTPException(status_code=400, detail="GeoJSON must be an object")

    try:
        payload_size = len(json.dumps(geojson, separators=(",", ":")).encode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="GeoJSON is not JSON serializable") from exc
    if payload_size > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Study-area payload exceeds the {max_bytes} byte limit",
        )

    # Refuse an over-large outline before GEOS touches it. The post-repair count
    # below still runs, because repairing a self-intersection can add vertices.
    if max_vertices is not None:
        raw_vertices = _raw_position_count(geojson)
        if raw_vertices > max_vertices:
            raise HTTPException(
                status_code=413,
                detail=f"Study area has too many vertices (limit: {max_vertices})",
            )

    # Reproject here, once, so every route -- generate, lookup, canonicalize --
    # reads the same WGS84 outline. A CRS declared on a FeatureCollection root
    # used to be ignored by its Features, so UTM metres were accepted as degrees
    # and an Arc 1960 boundary was silently offset by hundreds of metres. This
    # runs after the byte and raw-vertex caps: transforming a vast outline before
    # admission would spend the time the caps exist to avoid.
    geojson = _reproject_geojson_to_wgs84(geojson)

    input_type = geojson.get("type")
    if input_type == "FeatureCollection":
        features = geojson.get("features")
        if not isinstance(features, list) or not features:
            raise HTTPException(status_code=400, detail="FeatureCollection must contain polygons")
        extracted = [_polygon_geometry(feature) for feature in features]
        properties: dict[str, Any] = {}
    elif input_type in {"Feature", "Polygon", "MultiPolygon"}:
        extracted = [_polygon_geometry(geojson)]
        properties = geojson.get("properties", {}) if input_type == "Feature" else {}
        if not isinstance(properties, dict):
            properties = {}
    else:
        raise HTTPException(
            status_code=400,
            detail="GeoJSON must be a Feature, FeatureCollection, Polygon, or MultiPolygon",
        )

    geometries = [geom for geom, _reason in extracted]
    repairs = sorted({reason for _geom, reason in extracted if reason})

    if max_vertices is not None:
        vertex_count = sum(
            _position_count(mapping(geom).get("coordinates")) for geom in geometries
        )
    if max_vertices is not None and vertex_count > max_vertices:
        raise HTTPException(
            status_code=413,
            detail=f"Study area has too many vertices (limit: {max_vertices})",
        )

    merged = unary_union(geometries)
    if merged.is_empty or merged.geom_type not in {"Polygon", "MultiPolygon"} or not merged.is_valid:
        raise HTTPException(status_code=400, detail="Study-area polygons cannot be combined safely")

    if repairs:
        # Reported rather than silent: a caller should know the boundary was fixed.
        properties = {**properties, "geometry_repaired": "; ".join(repairs)}

    return {
        "type": "Feature",
        "properties": properties,
        "geometry": mapping(merged),
    }


def aoi_bbox(feature: dict) -> list[float]:
    """Derive bounds from canonical geometry; handles Polygon and MultiPolygon."""
    geom, _reason = _polygon_geometry(feature)
    minx, miny, maxx, maxy = geom.bounds
    if minx < -180 or maxx > 180 or miny < -90 or maxy > 90 or minx >= maxx or miny >= maxy:
        raise HTTPException(status_code=400, detail="Study-area coordinates must be valid WGS84 longitude/latitude")
    return [float(minx), float(miny), float(maxx), float(maxy)]


def _bbox_area_km2(bbox: list[float]) -> float:
    """Geodesic area of the bounding box used by STAC and raster reads."""
    minx, miny, maxx, maxy = bbox
    area_m2, _ = WGS84_GEOD.geometry_area_perimeter(box(minx, miny, maxx, maxy))
    return abs(area_m2) / 1_000_000


def _geometry_area_km2(feature: dict) -> Optional[float]:
    """Geodesic area of the polygon itself, not of its bounding box.

    A thin diagonal conservancy has a bounding box many times its real extent:
    a measured 600 km2 unit was reported as 12,305 km2 because the KPI was the
    rectangle. The box remains the admission budget -- STAC and COG reads pay
    for the rectangle -- but the area reported to a reader is the polygon.
    """
    try:
        geom, _reason = _polygon_geometry(feature)
        area_m2, _perimeter = WGS84_GEOD.geometry_area_perimeter(geom)
    except Exception:  # noqa: BLE001 - a malformed outline has no area to report
        return None
    return abs(area_m2) / 1_000_000.0


def validate_for_lookup(geojson: dict) -> dict:
    """Admission for a cached lookup rather than a raster analysis.

    Keeps the payload and geometry checks, drops the area cap entirely, and
    allows a far higher vertex count, because nothing here reads pixels. Without
    this the precomputed portfolio is unreachable for the areas it was built for:
    the largest conservancy has a 5,510 km2 bounding box and tens of thousands of
    vertices.
    """
    # One payload cap, inherited. The vertex cap is waived because a lookup parses
    # and hashes without ever iterating vertices, so a detailed boundary costs it
    # nothing; a second cap pair here only created a second thing to keep in sync.
    feature = canonicalize_geojson(
        geojson, max_bytes=MAX_GEOJSON_BYTES, max_vertices=MAX_LOOKUP_VERTICES)
    bbox = aoi_bbox(feature)
    return {"feature": feature, "bbox": bbox, "bbox_area_km2": _bbox_area_km2(bbox),
            "geometry_area_km2": _geometry_area_km2(feature)}


def validate_aoi(
    geojson: dict,
    *,
    max_bytes: int = MAX_GEOJSON_BYTES,
    max_vertices: int = MAX_AOI_VERTICES,
    max_bbox_km2: float = MAX_SYNC_BBOX_KM2,
) -> dict:
    """Apply payload, vertex, and synchronous bounding-box admission limits."""
    feature = canonicalize_geojson(
        geojson,
        max_bytes=max_bytes,
        max_vertices=max_vertices,
    )
    bbox = aoi_bbox(feature)
    bbox_area_km2 = _bbox_area_km2(bbox)
    if bbox_area_km2 > max_bbox_km2:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Study-area bounding box is {bbox_area_km2:.1f} km²; "
                f"the synchronous limit is {max_bbox_km2:g} km²"
            ),
        )
    return {
        "feature": feature,
        "bbox": bbox,
        "bbox_area_km2": bbox_area_km2,
        "geometry_area_km2": _geometry_area_km2(feature),
    }


def normalize_geojson(geojson: dict) -> dict:
    """Backward-compatible name for callers that only need the canonical feature."""
    return canonicalize_geojson(geojson)

def _window_for_bbox(src, bbox_4326: list[float]):
    """Return the read window of ``src`` covering a WGS84 bounding box.

    ``from_bounds`` interprets its arguments in the raster's own CRS, so a
    geographic bbox has to be reprojected first. cop-dem-glo-30 and io-lulc-annual-v02 are
    published in EPSG:4326, which hid this; Sentinel-2 tiles are UTM.
    """
    from rasterio.windows import from_bounds

    source_crs = src.crs
    if source_crs is None or source_crs.to_epsg() == 4326:
        target = bbox_4326
    else:
        transformer = Transformer.from_crs(CRS.from_epsg(4326), source_crs, always_xy=True)
        xs, ys = transformer.transform(
            [bbox_4326[0], bbox_4326[0], bbox_4326[2], bbox_4326[2]],
            [bbox_4326[1], bbox_4326[3], bbox_4326[1], bbox_4326[3]],
        )
        # The bbox must be transformed point-by-point into the target CRS
        # before from_bounds, otherwise a hand-built [minx, miny, maxx, maxy]
        # in UTM space is a thousands-of-metres-away window whose float
        # overflow (col_off=-450718) intersects to nothing.
        if not all(math.isfinite(v) for v in (min(xs), min(ys), max(xs), max(ys))):
            return None
        target = [min(xs), min(ys), max(xs), max(ys)]

    window = from_bounds(*target, transform=src.transform)
    # rasterio's intersection() raises WindowError on empty intersection;
    # treat that as "tile does not cover this AOI" rather than a failure.
    if window.width < 1 or window.height < 1:
        return None
    # from_bounds gives fractional offsets; round them before intersecting so
    # a float window 0.99 px wide does not intersect to exactly nothing.
    window = window.round_offsets()
    inter = window.intersection(rio.windows.Window(0, 0, src.width, src.height))
    if inter.width < 1 or inter.height < 1:
        return None
    window = inter
    # Whole-pixel windows are required for GDAL to serve a request from a COG
    # overview instead of the full-resolution blocks, and they are the single
    # biggest lever on read latency for remote imagery.
    aligned = window.round_offsets()
    return Window(aligned.col_off, aligned.row_off,
                max(1, int(round(window.width))), max(1, int(round(window.height))))


def _iter_tile_windows(src, bbox: list[float]):
    """Deprecated shim kept for the EPSG:4326 raster path."""
    from rasterio.windows import from_bounds

    window = from_bounds(*bbox, transform=src.transform).intersection(
        rio.windows.Window(0, 0, src.width, src.height)
    )
    if window.width < 1 or window.height < 1:
        return None
    return window


def _equal_area_masked_tiles(asset_hrefs: list[str], geojson: dict, *,
                             resolution_m: Optional[float] = None,
                             resampling: Resampling = Resampling.nearest):
    """Yield masked, in-AOI arrays for every source tile, skipping empty overlaps.

    A study area can straddle many source tiles, so the statistics are accumulated
    per tile. Mosaicking is unnecessary for a zonal mean and would multiply peak
    memory by the number of tiles. ``crop=True`` already restricts the read to the
    part of each tile inside the AOI; the explicit window check only avoids
    opening tiles that cannot contribute.

    When ``resolution_m`` is given, the source is read through the COG overview
    closest to (and not finer than) that resolution, then warped to the target
    grid. The Esri 10 m land-cover COG is 66,794 x 88,550 with overviews at
    20/40/80/160/320 m; a 16,000 km2 AOI at 250 m reads ~625k overview pixels
    instead of ~160M native pixels. Without this, a large land-cover read
    exhausts the worker and retries.
    """
    geometry = geojson["geometry"]
    bbox = _feature_bbox(geojson)
    target_crs = None
    target_transform = None
    target_width = target_height = 0
    geom_for_read = None
    if resolution_m:
        from rasterio.vrt import WarpedVRT
        from rasterio.warp import transform_bounds, transform_geom

        target_crs = _target_crs(bbox)
        west, south, east, north = transform_bounds("EPSG:4326", target_crs, *bbox)
        target_width = max(1, int(math.ceil((east - west) / resolution_m)))
        target_height = max(1, int(math.ceil((north - south) / resolution_m)))
        target_transform = transform_from_bounds(
            west, south, east, north, target_width, target_height)
        geom_for_read = transform_geom(
            CRS.from_epsg(4326), target_crs, mapping(shape(geometry)))

    for href in asset_hrefs:
        signed = planetary_computer.sign(href)
        if resolution_m and target_crs is not None:
            try:
                with rio.open(signed) as probe:
                    overviews = probe.overviews(1)
                    native_res = float(probe.res[0]) if probe.res else 0.0
                level = 0
                if overviews and native_res:
                    # The finest overview no coarser than the target: the 160 m
                    # overview for a 250 m read, not the 320 m one.
                    candidates = [
                        index for index, factor in enumerate(overviews)
                        if native_res * factor <= resolution_m
                    ]
                    if candidates:
                        level = candidates[-1]
                with rio.open(signed, OVERVIEW_LEVEL=level) as src:
                    with WarpedVRT(src, crs=target_crs, transform=target_transform,
                                   width=target_width, height=target_height,
                                   resampling=resampling, nodata=src.nodata) as vrt:
                        clipped, out_transform = mask(
                            vrt, [geom_for_read], crop=True, nodata=src.nodata)
                        if clipped.size == 0:
                            continue
                        yield vrt, clipped, out_transform
                continue
            except Exception as exc:  # noqa: BLE001 - empty intersection for this tile
                if ("Intersection is empty" in str(exc)
                        or type(exc).__name__ == "WindowError"
                        or "do not overlap" in str(exc)):
                    continue
                raise

        with rio.open(signed) as src:
            win = _window_for_bbox(src, bbox)
            if win is None:
                continue
            if not (0 <= win.col_off < src.width and 0 <= win.row_off < src.height):
                logger.debug("landcover/DEM tile skipped (window out of bounds): %s", win)
                continue
            if win.width < 1 or win.height < 1:
                continue
            # mask() expects geometries in the raster's own CRS. The geometry
            # is in WGS84, so on a UTM tile (IO LULC v02) reproject it first
            # or rasterio reports "Input shapes do not overlap raster".
            src_crs = src.crs
            if src_crs is None or src_crs.to_epsg() == 4326:
                geom_for_read = geometry
            else:
                from rasterio.warp import transform_geom as _tgeom
                from pyproj import CRS as _C
                geom_for_read = _tgeom(_C.from_epsg(4326), src_crs, mapping(shape(geometry)))
            try:
                clipped, out_transform = mask(
                    src, [geom_for_read], crop=True, nodata=src.nodata)
            except Exception as exc:  # noqa: BLE001 - empty intersection for this tile
                if "Intersection is empty" in str(exc) or type(exc).__name__ == "WindowError" or "do not overlap" in str(exc):
                    continue
                raise
            if clipped.size == 0:
                continue
            yield src, clipped, out_transform


def _as_feature(geojson: dict) -> dict:
    """Return a Feature for a Feature, FeatureCollection or bare geometry."""
    if geojson.get("type") == "FeatureCollection":
        features = geojson.get("features") or []
        return features[0] if features else geojson
    if geojson.get("type") == "Feature":
        return geojson
    return {"type": "Feature", "properties": {}, "geometry": geojson}


def _feature_bbox(geojson: dict) -> list[float]:
    minx, miny, maxx, maxy = shape(geojson["geometry"]).bounds
    return [float(minx), float(miny), float(maxx), float(maxy)]


# Elevation percentiles come from a fixed-bin histogram rather than from every
# pixel: a 100 km2 AOI is ~110k values and a large one is millions, while the
# histogram is a few thousand integers whatever the area.
_DEM_HIST_MIN_M = -500.0
_DEM_HIST_MAX_M = 9000.0
_DEM_HIST_STEP_M = 1.0
_DEM_HIST_BINS = int((_DEM_HIST_MAX_M - _DEM_HIST_MIN_M) / _DEM_HIST_STEP_M) + 1


def _histogram(values: np.ndarray) -> np.ndarray:
    idx = np.clip(
        ((values - _DEM_HIST_MIN_M) / _DEM_HIST_STEP_M).astype(np.int64),
        0,
        _DEM_HIST_BINS - 1,
    )
    return np.bincount(idx.ravel(), minlength=_DEM_HIST_BINS).astype(np.int64)


def _histogram_percentile(hist: np.ndarray, q: float) -> float:
    total = int(hist.sum())
    if total == 0:
        return float("nan")
    target = q * total
    cumulative = 0
    for index, count in enumerate(hist):
        cumulative += int(count)
        if cumulative >= target:
            return _DEM_HIST_MIN_M + (index + 0.5) * _DEM_HIST_STEP_M
    return _DEM_HIST_MAX_M


def _hist_value(hist: np.ndarray, q: float, low: float, step: float) -> Optional[float]:
    total = int(hist.sum())
    if total == 0:
        return None
    target = q * total
    cumulative = 0
    for index, count in enumerate(hist):
        cumulative += int(count)
        if cumulative >= target:
            return low + (index + 0.5) * step
    return low + len(hist) * step


def _terrain_summary(slope_hist, slope_total, slope_count,
                     aspect_counts, rugged_hist, rugged_total, rugged_count,
                     pixel_size_m: float) -> dict:
    """Human-scale terrain context from the DEM gradients.

    These are the numbers a reviewer actually asks for: how steep is the site,
    which way does it face, and how broken is the ground. They are reported as
    distributions, not just means, because a 3 degree mean can hide a cliff.
    """
    if not slope_count or not slope_hist.size:
        return {}
    total = int(slope_hist.sum())
    if not total:
        return {}
    classes = {}
    edges = (0, 2, 5, 10, 20, 90)
    names = ("flat", "gentle", "moderate", "steep", "very steep")
    for index, name in enumerate(names):
        lower, upper = edges[index], edges[index + 1]
        classes[name] = round(float(slope_hist[lower:upper].sum()) / total * 100.0, 1)
    aspect_total = int(aspect_counts.sum())
    aspect_dominant = None
    aspect_pct = None
    north_pct = south_pct = None
    # Aspect is only meaningful where there is a slope to face. On a plateau
    # 0.6% of pixels can clear the 2 degree threshold and all fall in one bin,
    # which produced a confident "100% west-facing" from ninety pixels. Require
    # at least 100 sloped pixels and 1% of the area before naming an aspect.
    if aspect_total >= 100 and aspect_total / total >= 0.01:
        index = int(np.argmax(aspect_counts))
        aspect_dominant = _ASPECT_SECTORS[index]
        aspect_pct = round(float(aspect_counts[index]) / aspect_total * 100.0, 1)
        north_pct = round(float(aspect_counts[[7, 0, 1]].sum()) / aspect_total * 100.0, 1)
        south_pct = round(float(aspect_counts[[3, 4, 5]].sum()) / aspect_total * 100.0, 1)
    slope_p95 = _hist_value(slope_hist, 0.95, 0.0, 1.0)
    rugged_p95 = _hist_value(rugged_hist, 0.95, 0.0, 1.0) if rugged_count else None
    return {
        "terrain": {
            "slope_mean_deg": round(slope_total / slope_count, 2),
            "slope_p95_deg": None if slope_p95 is None else round(slope_p95, 2),
            "slope_classes_pct": classes,
            "aspect_dominant": aspect_dominant,
            "aspect_dominant_pct": aspect_pct,
            "north_facing_pct": north_pct,
            "south_facing_pct": south_pct,
            "ruggedness_mean_m": round(rugged_total / rugged_count, 2) if rugged_count else None,
            "ruggedness_p95_m": None if rugged_p95 is None else round(rugged_p95, 2),
        },
    }


_ASPECT_SECTORS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
def _terrain_derivatives(values: np.ndarray, transform, crs, nodata):
    """Slope, aspect and Riley ruggedness from one DEM block.

    The source is a surface-elevation raster, so slope is the gradient of that
    surface and not a land-cover class. Pixel size is converted to metres before
    the gradient: a 0.000277 degree pixel is ~30 m east-west but ~30.7 m
    north-south, and calling them both 0.000277 made every slope too shallow.
    """
    if values.ndim != 2 or values.size < 9:
        return None
    # ``clipped`` is a masked array: the mask is the AOI, and the underlying
    # values outside it are not terrain. Reading only ``isfinite`` let those
    # pixels through as if they were elevation, which is why a flat 137-169 m
    # Galana rectangle reported a 70 degree p95 slope and 10% "very steep".
    if np.ma.isMaskedArray(values):
        outside = np.ma.getmaskarray(values)
        filled = np.ma.filled(values, np.nan).astype("float64")
    else:
        outside = np.zeros(values.shape, dtype=bool)
        filled = values.astype("float64")
    if nodata is not None:
        filled = np.where(filled == nodata, np.nan, filled)
    # GLO-30 publishes its void fill as 0 m, not a nodata flag. In an inland
    # highland AOI that is never sea level, and leaving it in made every void
    # edge a false 76 degree scarp. The elevation statistics already drop a
    # large 0 m bin; the derivatives must do the same or they contradict it.
    filled = np.where(filled == 0.0, np.nan, filled)
    valid = np.isfinite(filled) & ~outside
    if int(valid.sum()) < 9:
        return None

    rows, cols = values.shape
    xres = abs(float(transform.a))
    yres = abs(float(transform.e))
    if crs is not None and getattr(crs, "is_geographic", False):
        lat = float(transform.f) + float(transform.e) * rows / 2.0
        xres = xres * 111_320.0 * math.cos(math.radians(lat))
        yres = yres * 110_540.0
    if xres <= 0 or yres <= 0:
        return None

    grad_row, grad_col = np.gradient(filled, yres, xres)
    # numpy's first axis grows southward; flip it so the gradient is northward.
    dz_dnorth = -grad_row
    slope = np.degrees(np.arctan(np.hypot(grad_col, dz_dnorth)))
    aspect = (np.degrees(np.arctan2(-grad_col, -dz_dnorth)) + 360.0) % 360.0

    padded = np.pad(filled, 1, mode="constant", constant_values=np.nan)
    neighbours = (
        padded[0:-2, 0:-2], padded[0:-2, 1:-1], padded[0:-2, 2:],
        padded[1:-1, 0:-2], padded[1:-1, 2:],
        padded[2:, 0:-2], padded[2:, 1:-1], padded[2:, 2:],
    )
    # The derivative is only defined where the pixel and all eight neighbours
    # are real elevation. A finite pixel bordering nodata otherwise contributed
    # a NaN slope and the summary counted a value it could not report.
    valid &= np.stack([np.isfinite(n) for n in neighbours], axis=0).all(axis=0)
    diffs = np.stack([np.abs(filled - n) for n in neighbours], axis=0)
    count = np.sum(np.isfinite(diffs), axis=0)
    total = np.nansum(diffs, axis=0)
    rugged = np.divide(total, count, out=np.full(filled.shape, np.nan),
                       where=count > 0)
    return slope, aspect, rugged, valid, (xres + yres) / 2.0


def compute_raster_stats(asset_hrefs: list[str], geojson: dict, *,
                         resolution_m: Optional[float] = None) -> Dict[str, float]:
    """Accumulate DEM statistics on the equal-area grid across every tile."""
    total = 0.0
    total_sq = 0.0
    count = 0
    vmin: Optional[float] = None
    vmax: Optional[float] = None
    sampled = 0
    hist = np.zeros(_DEM_HIST_BINS, dtype=np.int64)
    slope_hist = np.zeros(90, dtype=np.int64)
    slope_total = 0.0
    slope_count = 0
    aspect_counts = np.zeros(8, dtype=np.int64)
    rugged_hist = np.zeros(1000, dtype=np.int64)
    rugged_total = 0.0
    rugged_count = 0
    terrain_resolution: Optional[float] = None
    try:
        for src, clipped, out_transform in _equal_area_masked_tiles(
                asset_hrefs, geojson,
                resolution_m=resolution_m, resampling=Resampling.bilinear):
            sampled += int(clipped[0].size)
            # ``clipped`` is masked: outside the AOI is not data. Converting it
            # to a plain array kept the fill zeros, which biased the mean and then
            # turned every circle edge into a false 70 degree slope.
            masked = clipped[0]
            arr = (np.ma.filled(masked, np.nan).astype("float64")
                   if np.ma.isMaskedArray(masked) else masked.astype("float64"))
            if src.nodata is not None:
                arr = np.where(arr == src.nodata, np.nan, arr)
            valid = arr[np.isfinite(arr)]
            if valid.size == 0:
                continue
            total += float(valid.sum())
            total_sq += float(np.square(valid).sum())
            count += int(valid.size)
            hist += _histogram(valid)

            derivatives = _terrain_derivatives(masked, out_transform, src.crs,
                                                src.nodata)
            if derivatives is not None:
                slope, aspect, rugged, mask, terrain_resolution = derivatives
                finite_slope = slope[np.isfinite(slope)]
                if finite_slope.size:
                    slope_total += float(finite_slope.sum())
                    slope_count += int(finite_slope.size)
                    slope_hist += np.bincount(
                        np.clip(finite_slope, 0, 89.999).astype(np.int64),
                        minlength=90)
                steep = np.isfinite(slope) & np.isfinite(aspect) & (slope >= 2.0)
                if steep.any():
                    sectors = ((aspect[steep] + 22.5) % 360.0 // 45.0).astype(np.int64)
                    aspect_counts += np.bincount(sectors, minlength=8)
                finite_rugged = rugged[np.isfinite(rugged)]
                if finite_rugged.size:
                    rugged_total += float(finite_rugged.sum())
                    rugged_count += int(finite_rugged.size)
                    rugged_hist += np.bincount(
                        np.clip(finite_rugged, 0, 999.999).astype(np.int64),
                        minlength=1000)
            tile_min = float(valid.min())
            tile_max = float(valid.max())
            vmin = tile_min if vmin is None else min(vmin, tile_min)
            vmax = tile_max if vmax is None else max(vmax, tile_max)
    except Exception as exc:  # noqa: BLE001 - detail stays in the server log
        logger.error("DEM computation error: %s: %s", type(exc).__name__, str(exc)[:200])
        return {"error": "elevation_unavailable"}

    if count == 0 or vmin is None or vmax is None:
        # Every sampled pixel was nodata: say so instead of reporting NaN, which
        # pydantic serialises as null and the client renders as a wrong terrain type.
        return {"error": "no_valid_elevation_pixels"}

    mean = total / count
    variance = max(0.0, (total_sq / count) - (mean * mean))
    std = math.sqrt(variance)
    p05 = _histogram_percentile(hist, 0.05)
    p95 = _histogram_percentile(hist, 0.95)
    # A large 0 m fill (a void or water mask in an inland highland AOI) is not a
    # real elevation. If the 0 bin holds more than 5% of the valid pixels, drop
    # it and recompute the distribution from the land pixels. A coastal AOI with
    # a little sea is untouched; a 16,000 km2 Mara AOI whose 5th percentile is
    # 0.5 m is not.
    zero_index = int(round((0.0 - _DEM_HIST_MIN_M) / _DEM_HIST_STEP_M))
    zero_count = int(hist[zero_index]) if 0 <= zero_index < _DEM_HIST_BINS else 0
    zero_fraction = (zero_count / count) if count else 0.0
    zero_excluded = 0
    if zero_count and zero_fraction > 0.05 and count - zero_count > 0:
        zero_excluded = zero_count
        count -= zero_count
        mean = total / count
        variance = max(0.0, (total_sq / count) - (mean * mean))
        std = math.sqrt(variance)
        reduced = hist.copy()
        reduced[zero_index] = 0
        p05 = _histogram_percentile(reduced, 0.05)
        p95 = _histogram_percentile(reduced, 0.95)
        above = np.nonzero(reduced[zero_index + 1:])[0]
        if above.size:
            vmin = _DEM_HIST_MIN_M + (zero_index + 1 + int(above[0]) + 0.5) * _DEM_HIST_STEP_M
    # Flag values far outside the bulk rather than presenting them as observed
    # fact; the terrain label is classified from the robust span.
    min_is_outlier = vmin < p05 - max(50.0, 3.0 * std)
    max_is_outlier = vmax > p95 + max(50.0, 3.0 * std)
    return {
        "mean": mean,
        "min": vmin,
        "max": vmax,
        "std": std,
        "p05": round(p05, 1),
        "p95": round(p95, 1),
        "min_is_outlier": bool(min_is_outlier),
        "max_is_outlier": bool(max_is_outlier),
        "zero_pixels_excluded": zero_excluded,
        "zero_fraction": round(zero_fraction, 4),
        "valid_pixel_count": count,
        "valid_pixel_fraction": round(count / sampled, 4) if sampled else 0.0,
        **_terrain_summary(slope_hist, slope_total, slope_count,
                           aspect_counts, rugged_hist, rugged_total, rugged_count,
                           terrain_resolution or 30.0),
    }


def interpret_terrain(dem: Dict[str, float]) -> Dict[str, Any]:
    if not dem or "error" in dem or "mean" not in dem:
        return dem

    # Guard every statistic: a single non-finite value used to fall through to the
    # "highly variable or mountainous" branch and mislabel the study area.
    values = {k: dem.get(k) for k in ("mean", "min", "max", "std")}
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values.values()):
        return {**dem, "error": "no_valid_elevation_pixels"}

    # Classify on the middle 90% when the percentiles are available. A single
    # void pixel (a 0 m minimum in an inland highland AOI) used to make a plain
    # plateau read as "highly variable or mountainous".
    p05 = dem.get("p05")
    p95 = dem.get("p95")
    if (isinstance(p05, (int, float)) and isinstance(p95, (int, float))
            and math.isfinite(p05) and math.isfinite(p95)):
        elevation_range = float(p95) - float(p05)
        terrain_range_basis = "p05–p95"
    else:
        elevation_range = dem["max"] - dem["min"]
        terrain_range_basis = "min–max"

    if elevation_range < 50:
        terrain = "relatively flat"
    elif elevation_range < 300:
        terrain = "moderately undulating"
    else:
        terrain = "highly variable or mountainous"

    return {
        **dem,
        "elevation_range_m": round(dem["max"] - dem["min"], 1),
        "robust_range_m": round(elevation_range, 1),
        "terrain_range_basis": terrain_range_basis,
        "terrain_type": terrain,
    }


def compute_landcover_percentages(asset_hrefs: list[str], geojson: dict, *,
                                 year: Optional[int] = None,
                                 resolution_m: Optional[float] = None) -> Dict[str, Any]:
    """Accumulate land-cover class counts on the equal-area grid for one year."""
    counts: Counter = Counter()
    sampled = 0
    for href in asset_hrefs:
        try:
            tiles = list(_equal_area_masked_tiles(
                [href], geojson,
                resolution_m=resolution_m, resampling=Resampling.nearest,
            ))
        except Exception as exc:  # noqa: BLE001 - one bad tile must not poison the rest
            if "Intersection is empty" in str(exc) or type(exc).__name__ == "WindowError" or "do not overlap" in str(exc):
                logger.warning("landcover tile skipped (no window intersection): %s", type(exc).__name__)
                continue
            logger.error("Landcover computation error: %s: %s", type(exc).__name__, str(exc)[:200])
            return {"error": "landcover_unavailable"}
        for src, clipped, _out_transform in tiles:
            sampled += int(clipped[0].size)
            arr = clipped[0]
            valid = (arr.compressed() if np.ma.isMaskedArray(arr)
                     else arr[arr != src.nodata] if src.nodata is not None else arr)
            valid = valid[np.isfinite(valid)]
            if valid.size == 0:
                continue
            # Class codes are small non-negative integers. np.bincount avoids
            # the float64 copy and the 160M-element Python list that made a
            # 10 m land-cover read of a large AOI exhaust memory and retry.
            histogram = np.bincount(valid.ravel(), minlength=256)
            counts.update({int(k): int(v) for k, v in enumerate(histogram) if v})

    total = sum(counts.values())
    if total == 0:
        return {"error": "no_valid_landcover_pixels"}

    percentages = {str(k): round((v / total) * 100, 2) for k, v in counts.items()}
    labeled = label_landcover(percentages)
    dominant_class = max(labeled, key=labeled.get)

    result: Dict[str, Any] = {
        "classes": labeled,
        "dominant_class": dominant_class,
        "dominant_percentage": labeled[dominant_class],
        "valid_pixel_count": total,
        "valid_pixel_fraction": round(total / sampled, 4) if sampled else 0.0,
    }
    if year is not None:
        result["year"] = year
        result["window"] = {"start": f"{year:04d}-01-01", "end": f"{year:04d}-12-31"}
        result["source_collection"] = "io-lulc-annual-v02"
    if resolution_m is not None:
        # The reader may be working from a COG overview (e.g. 160 m) to answer a
        # 250 m request. Record what was actually read, not the native 10 m.
        result["resolution_m"] = resolution_m
    return result

# --------------------------------------------------
# NDVI COMPUTATION: BOUNDED PLANETARY COMPUTER WORKFLOW
# --------------------------------------------------
# Grid CRS for the composite. EPSG:6933 is equal-area in metres, so a
# pixel is the same area everywhere. Valid to about 86 degrees latitude, so polar
# areas fall back to a local UTM zone. Declared once here (line 218); the
# annotation at the NDVI section below is prose only and does not re-declare it.
_EASE_GRID_MAX_LAT = 85.0


def _target_crs(bbox: list[float]):
    """Analysis CRS, falling back to a local UTM zone near the poles."""
    if abs(bbox[1]) <= _EASE_GRID_MAX_LAT and abs(bbox[3]) <= _EASE_GRID_MAX_LAT:
        return CRS.from_epsg(NDVI_TARGET_EPSG)
    centre_lon = (bbox[0] + bbox[2]) / 2.0
    centre_lat = (bbox[1] + bbox[3]) / 2.0
    zone = min(60, max(1, int((centre_lon + 180.0) / 6.0) + 1))
    return CRS.from_epsg((32700 if centre_lat < 0 else 32600) + zone)


def _vegetation_target_grid(bbox: list[float], resolution_m: int) -> tuple:
    """One projected output grid covering the AOI, in metres per pixel.

    Working in a projected CRS means the metres-per-pixel request is honoured
    exactly. A degree grid cannot do that, because a degree of longitude shrinks
    with latitude and silently halves the ground resolution away from the equator.
    """
    crs = _target_crs(bbox)
    transformer = Transformer.from_crs(CRS.from_epsg(4326), crs, always_xy=True)
    minx, miny = transformer.transform(bbox[0], bbox[1])
    maxx, maxy = transformer.transform(bbox[2], bbox[3])
    minx, maxx = min(minx, maxx), max(minx, maxx)
    miny, maxy = min(miny, maxy), max(miny, maxy)
    width = max(1, int(math.ceil((maxx - minx) / resolution_m)))
    height = max(1, int(math.ceil((maxy - miny) / resolution_m)))
    transform = transform_from_bounds(minx, miny, maxx, maxy, width, height)
    return crs, transform, width, height


def _read_window(src, window, target_res: Optional[float], resampling):
    """Read band 1 over a window at roughly ``target_res`` metres.

    Returns ``(values, transform)`` for the pixels actually read.

    Planetary Computer assets are single-band COGs with no band metadata, so the
    asset href already selects the band. Where a band is published finer than the
    requested resolution, reading a COG overview fetches a fraction of the bytes,
    but only if the *window* is expressed on the overview's own grid, which is why
    this is not just an ``out_shape`` argument.
    """
    win_transform = window_transform(window, src.transform)
    native = abs(src.transform.a) or 0.0
    if not target_res or native <= 0 or not window.width or not window.height:
        return src.read(1, window=window), win_transform

    factor = target_res / native
    if factor <= 1.05:
        # Source is already coarser than requested: read it as-is.
        return src.read(1, window=window), win_transform

    overviews = src.overviews(1) or []
    usable = [level for level in overviews if level <= factor * 1.5]
    if usable:
        level = min(usable)
        index = 2 + overviews.index(level)
        sub = Window(
            window.col_off / level, window.row_off / level,
            window.width / level, window.height / level,
        )
        try:
            values = src.read(index, window=sub)
            return values, win_transform * Affine.scale(level, level)
        except Exception:
            pass

    height = max(1, int(round(window.height / factor)))
    width = max(1, int(round(window.width / factor)))
    values = src.read(1, window=window, out_shape=(height, width), resampling=resampling)
    return values, win_transform * Affine.scale(
        window.width / width, window.height / height
    )


def _reproject_to_grid(values: np.ndarray, src_transform, src_crs, target, resampling, nodata):
    """Warp a source block onto the shared output grid.

    ``target`` is (crs, transform, width, height); numpy arrays are (rows, cols).
    """
    out = np.full((target[3], target[2]), nodata, dtype="float32")
    reproject(
        source=values,
        destination=out,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=target[1],
        dst_crs=target[0],
        resampling=resampling,
        src_nodata=None,
        # GDAL must not be told the destination no-data value is NaN: it then
        # treats every output pixel as no data and writes nothing at all. The
        # buffer is pre-filled instead, and left untouched where nothing lands.
        dst_nodata=None,
    )
    return out


def _read_asset(item, asset: str, bbox, resolution_m: int, resampling, grid_shape=None):
    """Open one asset and return ``(values, transform, crs)`` for the AOI window."""
    with rio.open(planetary_computer.sign(item.assets[asset].href)) as src:
        window = _window_for_bbox(src, bbox)
        if window is None:
            return None
        values, transform = _read_window(src, window, resolution_m, resampling)
        if values is None:
            return None
        if grid_shape is not None and values.shape != grid_shape:
            values = _resize_nearest(values, grid_shape)
        return values, transform, src.crs


def _scene_index_on_grid(item, sensor: Sensor, target, bbox, resolution_m: int):
    """Per-pixel NDVI for one scene on the shared output grid.

    A product sensor reads a finished index. A band sensor computes the ratio after
    applying the sensor's scale and offset, which for Landsat is the difference
    between a plausible number and a wrong one: the -0.2 reflectance offset does
    not cancel in the ratio, and skipping it moves NDVI by tens of percent.
    """
    try:
        if sensor.computes_ndvi:
            red = _read_asset(item, sensor.red, bbox, resolution_m, Resampling.average)
            if red is None:
                return None
            grid_shape = red[0].shape
            nir = _read_asset(item, sensor.nir, bbox, resolution_m,
                              Resampling.average, grid_shape)
            if nir is None:
                return None
            # Reflectance units before any arithmetic. Sentinel-2 L2A is a plain
            # uint16 ratio; Landsat needs the published scale and offset.
            red_f = red[0].astype("float32") * sensor.scale + sensor.offset
            nir_f = nir[0].astype("float32") * sensor.scale + sensor.offset
            with np.errstate(divide="ignore", invalid="ignore"):
                index = (nir_f - red_f) / (nir_f + red_f + 1e-8)
            index = np.where(np.isfinite(index), index, np.nan)
            index_transform, index_crs = red[1], red[2]
        else:
            product = _read_asset(item, sensor.ndvi_asset, bbox, resolution_m,
                                  Resampling.average)
            if product is None:
                return None
            index = product[0].astype("float32") * sensor.scale + sensor.offset
            index = np.where(np.isfinite(index), index, np.nan)
            index_transform, index_crs = product[1], product[2]
            grid_shape = index.shape

        on_grid = _reproject_to_grid(index, index_transform, index_crs, target,
                                     Resampling.bilinear, np.nan)

        if sensor.cloud:
            cloud = _read_asset(item, sensor.cloud, bbox, resolution_m,
                                Resampling.nearest, grid_shape)
            if cloud is not None:
                classes = _reproject_to_grid(
                    cloud[0].astype("float32"), cloud[1], cloud[2], target,
                    Resampling.nearest, -1.0,
                )
                on_grid[~cloud_mask(sensor, on_grid, classes)] = np.nan

        # Discard implausible values rather than trusting a class that flags bright
        # desert as cloud. A product sensor is already masked by its producer, but
        # the guard is cheap and the fill range is common.
        on_grid[~plausible(on_grid)] = np.nan
        return on_grid
    except Exception as exc:  # noqa: BLE001 - one bad scene must not fail the request
        print(f"vegetation scene skipped ({getattr(item, 'id', '?')}): "
              f"{type(exc).__name__}: {str(exc)[:120]}", file=sys.stderr)
        return None


async def _search_items(
    bbox: list[float],
    sensor: Sensor,
    max_scenes: int,
    window_start: str = "",
    window_end: str = "",
) -> list:
    """Fetch scenes for a sensor from the STAC API, retrying transient failures.

    The STAC API is the index for scene searches: it is spatially indexed on the
    server and current. The GeoParquet snapshot is deliberately not used here --
    its Landsat/Sentinel-2 parts are large, the provider's files are not
    spatially ordered, and the snapshots lag the API. GeoParquet remains the
    bulk index for the monthly MODIS baseline (pc_geoparquet.month_assets).

    pystac_client is synchronous, so the search runs in a worker thread. The
    whole search, including retries, is bounded by ASSET_SEARCH_SECONDS; a slow
    API returns no scenes instead of stalling the event loop.
    """
    if not window_start or not window_end:
        window_start, window_end = _resolve_window(None, None, 90)
    time_window = f"{window_start}/{window_end}"

    def search_once() -> list:
        catalog = pystac_client.Client.open(STAC_URL)
        # Candidates must exceed the number of scenes actually used, or the
        # cloud-cover sort below has nothing to choose from. Capping the pool at
        # ``max_scenes`` returned only the most recent items, so a request for a
        # 30-year window silently produced a composite of the last six weeks.
        pool = max(4 * max_scenes, 50)
        arguments: dict[str, Any] = {
            "collections": [sensor.collection],
            "bbox": bbox,
            "datetime": time_window,
            "limit": pool,
            "max_items": pool,
        }
        # A product sensor is already cloud-masked, so there is no reason to spend
        # the scene budget on a cloudy scene.
        if sensor.cloud_mask != "product":
            arguments["query"] = {"eo:cloud_cover": {"lt": 30}}
        return list(catalog.search(**arguments).items())[:pool]

    deadline = time.monotonic() + ASSET_SEARCH_SECONDS
    for attempt in range(3):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            items = await asyncio.wait_for(
                asyncio.to_thread(search_once), timeout=remaining)
            if not items:
                return []
            if sensor.cloud_mask != "product":
                # Anchor the composite to the *latest year* of the window:
                # least-cloudy first, but only within scenes whose datetime
                # sits in the edge year (the year of window_end). Both a
                # 1-year and a 5-year window ending 2026-11-10 pin to 2026
                # scenes, so the anchor date does not move when the window
                # widens and the same area reads the same season.
                try:
                    edge = datetime.date.fromisoformat(window_end[:10]) if window_end else datetime.date.today()
                except Exception:
                    edge = datetime.date.today()
                edge_year = f"{edge.year:04d}"
                def _edge_year(item) -> int:
                    try:
                        stamp = getattr(item, "datetime", None) or getattr(item, "start_datetime", None)
                        return 0 if str(stamp)[:4] == edge_year else 1
                    except Exception:
                        return 1
                items.sort(key=lambda item: (
                    _edge_year(item),
                    (item.properties or {}).get("eo:cloud_cover", 100.0),
                ))
            else:
                # MODIS publishes datetime=null and only start_datetime, so the
                # default ordering is by recency using the field that exists.
                items.sort(key=_item_start_datetime, reverse=True)
            return items[:max_scenes]
        except asyncio.TimeoutError:
            if attempt == 2 or time.monotonic() >= deadline:
                print(f"STAC search timed out after {ASSET_SEARCH_SECONDS:.0f}s "
                      f"for {sensor.id}", file=sys.stderr)
                return []
            await asyncio.sleep(0.5 * (2 ** attempt))
        except Exception:
            if attempt == 2:
                print(f"STAC search failed after 3 attempts for {sensor.id}", file=sys.stderr)
                return []
            await asyncio.sleep(0.5 * (2 ** attempt))
    return []


def _item_start_datetime(item) -> float:
    """Sort key that works whether or not an item sets ``datetime``.

    MODIS items on Planetary Computer carry ``datetime: null`` and only populate
    ``start_datetime``, so sorting on ``datetime`` raises a TypeError on them.
    """
    for value in (getattr(item, "datetime", None), getattr(item, "start_datetime", None)):
        if value is not None:
            return value.timestamp()
    return 0.0


def _resize_nearest(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    rows = (np.arange(shape[0]) * arr.shape[0] // max(1, shape[0])).clip(0, arr.shape[0] - 1)
    cols = (np.arange(shape[1]) * arr.shape[1] // max(1, shape[1])).clip(0, arr.shape[1] - 1)
    return arr[np.ix_(rows, cols)]


def _load_and_summarize_ndvi(
    items: list,
    bbox: list[float],
    geojson_geom: dict,
    resolution_m: int,
    sensor: Sensor,
    sensor_reason: str = "",
    window: Optional[dict] = None,
    cog_path: Optional[str] = None,
) -> dict:
    """Build a per-pixel median NDVI composite and summarize it.

    Sensor-parameterised: a band sensor computes the index from red and NIR after
    applying the sensor's radiometric scale and offset, while a product sensor
    reads a finished index the producer has already cloud-masked.
    """
    target = _vegetation_target_grid(bbox, resolution_m)
    geometry = shape(geojson_geom)
    in_aoi = _geometry_mask_on_grid(geometry, target, bbox)

    scenes: list[np.ndarray] = []
    scene_ids: list[str] = []
    scene_dates: list[str] = []
    for item in items:
        grid = _scene_index_on_grid(item, sensor, target, bbox, resolution_m)
        if grid is None:
            continue
        grid = np.where(in_aoi, grid, np.nan)
        if not np.isfinite(grid).any():
            continue
        scenes.append(grid)
        scene_ids.append(item.id)
        stamp = _item_start_datetime(item)
        scene_dates.append(
            datetime.datetime.fromtimestamp(stamp, datetime.UTC).date().isoformat()
            if stamp else None
        )

    provenance = sensor.provenance()

    if not scenes:
        return {
            "status": "unavailable",
            "source": "Planetary Computer",
            "sensor": provenance,
            "sensor_reason": sensor_reason,
            "scenes_examined": len(items),
            "warning": (
                f"No usable {sensor.label} pixels were available for this study area. "
                "Every candidate scene was flagged as cloud, shadow or snow over the "
                "study area, so no vegetation value is reported rather than reporting cloud."
            ),
        }

    stack = np.stack(scenes)
    with warnings.catch_warnings():
        # Pixels with no valid observation in any scene are all-NaN by design.
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        median_ndvi = np.nanmedian(stack, axis=0)
    observed = np.isfinite(median_ndvi)
    values = median_ndvi[observed]
    if cog_path:
        # Write the median composite as a tiled GeoTIFF with overviews so the
        # map can render it through rio-tiler at any zoom without re-reading
        # the scenes. The composite is the map layer; the summary stays stats.
        try:
            os.makedirs(os.path.dirname(cog_path), exist_ok=True)
            _crs, _transform, _width, _height = target
            profile = {
                "driver": "GTiff", "width": _width, "height": _height,
                "count": 1, "dtype": "float32", "crs": _crs,
                "transform": _transform, "nodata": -9999.0,
                "tiled": True, "blockxsize": 512, "blockysize": 512,
                "compress": "DEFLATE",
            }
            with rio.open(cog_path, "w", **profile) as dst:
                dst.write(np.nan_to_num(median_ndvi, nan=-9999.0).astype("float32"), 1)
                dst.build_overviews([2, 4, 8, 16])
        except Exception as exc:
            logger.warning("NDVI COG write failed: %s: %s", type(exc).__name__, str(exc)[:160])
    if values.size == 0:
        return {
            "status": "unavailable",
            "source": "Planetary Computer",
            "sensor": provenance,
            "sensor_reason": sensor_reason,
            "scenes_examined": len(items),
            "warning": (
                f"Scene-quality masking left no valid {sensor.label} pixels."
            ),
        }

    covered = float(observed.sum()) / float(in_aoi.size)
    return {
        "status": "ok",
        "source": "Planetary Computer",
        "sensor": provenance,
        "sensor_reason": sensor_reason,
        "window": window or {},
        "mean": float(values.mean()),
        "min": float(values.min()),
        "max": float(values.max()),
        "std": float(values.std()),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "scene_count": len(scenes),
        "scenes_examined": len(items),
        "resolution_m": resolution_m,
        "valid_pixel_count": int(values.size),
        "valid_pixel_fraction": round(covered, 4),
        "method": (
            f"{sensor.id}_median_composite"
            if sensor.computes_ndvi
            else f"{sensor.id}_product_composite"
        ),
        "scene_ids": scene_ids,
        "scene_dates": [d for d in scene_dates if d],
        "tile_path": cog_path,
    }


def _geometry_mask_on_grid(geometry, target, bbox: list[float]) -> np.ndarray:
    """Rasterise the study-area polygon onto the target grid.

    ``target`` is (crs, transform, width, height): numpy wants ``out_shape`` as
    (rows, cols) while ``transform_from_bounds`` wants (width, height), so the two
    are supplied in opposite order on purpose.
    """
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom

    _crs, transform, width, height = target
    # geometry_mask does not reproject: the study area arrives in WGS84 but the
    # grid is projected, so it has to be converted before rasterising.
    projected = transform_geom(CRS.from_epsg(4326), target[0], mapping(geometry))
    return ~geometry_mask(
        [projected],
        out_shape=(height, width),
        transform=transform,
        all_touched=True,
    )


def _target_bounds(target, bbox: list[float]) -> tuple[float, float, float, float]:
    crs, transform, width, height = target
    minx, maxy = transform * (0, 0)
    maxx, miny = transform * (width, height)
    return minx, miny, maxx, maxy



async def compute_vegetation_index(
    bbox: list[float],
    geojson_geom: dict,
    max_area_km2: float = MAX_SYNC_BBOX_KM2,
    max_scenes: int = MAX_PC_SCENES,
    resolution_m: int = 20,
    sensor_id: str = "auto",
    window_days: int = 90,
    start: Optional[str] = None,
    end: Optional[str] = None,
    cog_path: Optional[str] = None,
) -> dict:
    """Compute a bounded vegetation index from Planetary Computer only.

    The sensor is chosen by :func:`sensors.select_sensor` unless one is named.
    Nothing is ever silently downgraded: a study area past the cap, or a window
    the chosen sensor does not cover, produces an explicit reason.
    """
    bbox_area_km2 = _bbox_area_km2(bbox)
    # An explicit range is what makes a historical question answerable at all: a
    # lookback from today cannot reach 1997, which is the question the conservancy
    # audience actually asked.
    try:
        window_start, window_end = _resolve_window(start, end, window_days)
        sensor, reason = select_sensor(
            sensor_id, window_start=window_start, bbox_area_km2=bbox_area_km2
        )
    except ValueError as exc:
        return {
            "status": "unavailable",
            "source": "Planetary Computer",
            "warning": str(exc),
        }

    # MODIS is a 250 m product, so the cap that guards a 10 m or 30 m source does
    # not apply to it: the whole point is that it covers areas the others cannot.
    cap = max_area_km2 if sensor.id != "modis" else float("inf")
    if bbox_area_km2 > cap:
        return {
            "status": "skipped",
            "source": "Planetary Computer",
            "sensor": sensor.provenance(),
            "sensor_reason": reason,
            "bbox_area_km2": round(bbox_area_km2, 2),
            "warning": (
                f"A {sensor.label} index is available for bounding boxes up to "
                f"{max_area_km2:g} km²; use a smaller study area for this "
                "synchronous analysis."
            ),
        }

    if window_start < sensor.archive_start:
        return {
            "status": "skipped",
            "source": "Planetary Computer",
            "sensor": sensor.provenance(),
            "sensor_reason": reason,
            "window": {"start": window_start, "end": window_end},
            "warning": (
                f"{sensor.label} begins on {sensor.archive_start}, so the requested "
                f"window from {window_start} is not covered. Narrow the window or name a "
                "sensor whose archive reaches back that far."
            ),
        }

    bounded_scenes = min(max(sensor.default_max_scenes, MAX_PC_SCENES), max(1, int(max_scenes)))
    # This is the I/O-heavy, latency-sensitive path, so it has its own guard. On
    # exhaustion the caller still gets terrain and land cover with an explicit
    # reason, rather than a 429 for the whole request.
    try:
        await asyncio.wait_for(NDVI_SEMAPHORE.acquire(), timeout=NDVI_ACQUIRE_SECONDS)
    except asyncio.TimeoutError:
        return {
            "status": "unavailable",
            "source": "Planetary Computer",
            "sensor": sensor.provenance(),
            "warning": (
                "Vegetation analysis is busy right now. Terrain and land cover are "
                "unaffected; retry shortly for a vegetation value."
            ),
        }
    try:
        items = await _search_items(bbox, sensor, bounded_scenes, window_start, window_end)
        if not items:
            return {
                "status": "unavailable",
                "source": "Planetary Computer",
                "sensor": sensor.provenance(),
                "sensor_reason": reason,
                "sensor_reason": reason,
                "window": {"start": window_start, "end": window_end},
                "warning": (
                    f"No usable {sensor.label} scenes covered this study area between "
                    f"{window_start} and {window_end}."
                ),
            }
        try:
            return await asyncio.wait_for(
                run_blocking(
                    _load_and_summarize_ndvi, items, bbox, geojson_geom, resolution_m,
                    sensor, reason, {"start": window_start, "end": window_end}, cog_path,
                ),
                timeout=NDVI_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            return {
                "status": "unavailable",
                "source": "Planetary Computer",
                "sensor": sensor.provenance(),
                "warning": "Vegetation processing timed out; try a smaller study area.",
            }
        except Exception as exc:
            print(f"⚠️ vegetation processing failed ({sensor.id}): "
                  f"{type(exc).__name__}: {str(exc)[:120]}", file=sys.stderr)
            return {
                "status": "unavailable",
                "source": "Planetary Computer",
                "sensor": sensor.provenance(),
                "warning": "Vegetation could not be processed for this study area.",
            }
    finally:
        NDVI_SEMAPHORE.release()


def _resolve_window(start: Optional[str], end: Optional[str], window_days: int) -> tuple[str, str]:
    """Normalise an explicit date range, or fall back to a lookback from today.

    There is deliberately no upper bound on the span. A request takes at most
    ``MAX_PC_SCENES`` scenes however long the window is, so a decade costs the
    same as a month; a span limit set above any request a person would make was
    documentation pretending to be a control.
    """
    today = datetime.datetime.now(datetime.UTC).date()
    end_date = today if not end else _parse_date(end, "end")
    if start:
        start_date = _parse_date(start, "start")
    else:
        start_date = end_date - datetime.timedelta(days=max(1, window_days))
    if start_date > end_date:
        raise ValueError("window start must not be after the end")
    return start_date.isoformat(), end_date.isoformat()


def _parse_date(value: str, label: str) -> datetime.date:
    try:
        return datetime.date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"window {label} must be an ISO date (YYYY-MM-DD)") from exc


async def compute_median_ndvi(
    bbox: list[float],
    geojson_geom: dict,
    max_area_km2: float = MAX_SYNC_BBOX_KM2,
    max_scenes: int = MAX_PC_SCENES,
    resolution_m: int = 20,
) -> dict:
    """Sentinel-2 composite, kept for callers that want that sensor specifically.

    The sensor is chosen automatically by :func:`compute_vegetation_index`.
    """
    return await compute_vegetation_index(
        bbox, geojson_geom,
        max_area_km2=max_area_km2,
        max_scenes=max_scenes,
        resolution_m=resolution_m,
        sensor_id="sentinel-2",
    )


# --------------------------------------------------
# COUNTRY CONTEXT
# --------------------------------------------------

async def get_country_from_centroid(geojson_geom: dict) -> Optional[str]:
    """Return country name using Nominatim."""
    try:
        from shapely.geometry import shape
        centroid = shape(geojson_geom).centroid
        lat, lon = centroid.y, centroid.x

        resp = await asyncio.to_thread(
            requests.get,
            "https://nominatim.openstreetmap.org/reverse",
            params={
                "format": "json",
                "lat": lat,
                "lon": lon,
                "zoom": 4,
                "addressdetails": 1,
            },
            headers={"User-Agent": "GeoContextualize/1.0"},
            timeout=10.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            return data.get("address", {}).get("country")
    except Exception as e:
        print(f"⚠️ Country lookup failed: {e}", file=sys.stderr)
    return None


def _build_measures(dem, landcover, rainfall_context, requested_area_km2) -> list[dict]:
    """Uniform Measure list for a reading.

    One builder behind both readers -- the synchronous path and the read-from-
    artefacts path -- so a rainfall measure appears wherever the rainfall module
    is, not only on a synchronous read. Each Measure carries value, units,
    evidence, extent and (for a dynamic product) observed_through, all derived
    from the registry rather than restated.
    """
    measures: list[dict] = []
    if dem is not None and "mean" in dem:
        measures.append(measure.Measure(
            product_key="dem",
            value=round(dem["mean"], 1),
            units="m",
            extent=measure.Extent(
                requested_area_km2=requested_area_km2,
                covered_area_km2=requested_area_km2,
                native_resolution_m=30.0,
            ),
        ).describe())
    if landcover is not None and isinstance(landcover, dict) and landcover.get("status") == "ok":
        coverage = landcover.get("coverage")
        if coverage:
            measures.append(measure.Measure(
                product_key="landcover",
                value=coverage,
                units="%",
                extent=measure.Extent(
                    requested_area_km2=requested_area_km2,
                    covered_area_km2=requested_area_km2,
                    native_resolution_m=10.0,
                ),
            ).describe())
    if rainfall_context is not None and rainfall_context.get("status") == "ok":
        series = rainfall_context.get("series", [])
        window = rainfall_context.get("window", {})
        if series:
            total = round(sum(m.get("precip_mm", m.get("value", 0)) for m in series), 1)
            first_month = series[0].get("month")
            last_month = series[-1].get("month")
            # The series stops at the last month actually present, not at the end
            # of the window that was requested. Using window.end claimed a series
            # ran to today when the newest ERA5 month is months behind.
            observed_through = last_month or window.get("end")
            # A monthly series from one grid cell stands for the ground that cell
            # covers, once -- not once per month. Multiplying by months turned a
            # 772 km2 ERA5 cell into thousands of square kilometres of claimed
            # ground, and made "a single 28 km cell" contradict the number beside it.
            resolution_km = rainfall_context.get("resolution_km")
            if not isinstance(resolution_km, (int, float)) or resolution_km <= 0:
                resolution_km = 27.8 if rainfall_context.get("product") == "rainfall" else 5.6
            cell_area = float(resolution_km) ** 2
            grid_cells = rainfall_context.get("grid_cells")
            if isinstance(grid_cells, (int, float)) and grid_cells > 0:
                covered_area_km2 = round(grid_cells * cell_area, 1)
            else:
                covered_area_km2 = round(cell_area, 1)
            measures.append(measure.Measure(
                product_key=rainfall_context.get("product", "rainfall"),
                value=total,
                units="mm",
                extent=measure.Extent(
                    requested_area_km2=requested_area_km2,
                    covered_area_km2=covered_area_km2,
                    cell_count=grid_cells if isinstance(grid_cells, int) else None,
                    native_resolution_m=None,
                    native_grid_degrees=0.25 if rainfall_context.get("product") == "rainfall" else 0.05,
                    window_start=first_month or window.get("start"),
                    window_end=observed_through,
                ),
                observed_through=observed_through,
                extra={
                    "months": len(series),
                    "first_month": first_month,
                    "last_month": last_month,
                },
            ).describe())
    return measures


async def location_context_from_centroid(geojson_geom: dict) -> dict:
    """Where this outline is, as specific as the boundary service can say.

    GAUL resolves a point to the administrative chain -- country (ADM0), region
    (ADM1), district (ADM2) -- which is far more specific than a country name,
    and it is the service already in front of us for containment. A country
    name alone ("Kenya") says a boundary the size of a continent; the region and
    the district under it say the place. Nominatim's country name stays as the
    fallback when the boundary service has no unit for the point (open water, or
    outside its coverage). Location is auxiliary, so any failure degrades to
    "country only" rather than failing the read.
    """
    country = admin1 = admin2 = None
    try:
        from shapely.geometry import shape

        centroid = shape(geojson_geom).centroid
        import areas

        resolver = areas.GaulResolver()
        payload = await asyncio.to_thread(resolver.containing, centroid.y, centroid.x)
        boundaries = payload.get("boundaries") or {}

        def name(level: str, field: str) -> Optional[str]:
            feature = (boundaries.get(level) or {}).get("feature") or {}
            return (feature.get("properties") or {}).get(field)

        country = name("l0", "gaul0_name")
        admin1 = name("l1", "gaul1_name")
        admin2 = name("l2", "gaul2_name")
    except Exception as exc:  # noqa: BLE001 - location is auxiliary; never fail the read
        print(f"admin-context lookup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    if not country:
        country = await get_country_from_centroid(geojson_geom)
    return {"country": country, "admin1": admin1, "admin2": admin2}


# --------------------------------------------------
# API ENDPOINT
# --------------------------------------------------
AVAILABLE_DATASETS = {
    "dem",
    "landcover",
    "landcover_history",
    "ndvi",
    "rainfall",
}


async def _timed(timer, coroutine):
    """Await a coroutine, recording how long it took, even if it raised.

    The timer has to be entered here, not merely constructed: an unentered timer
    reported the interval since the epoch, which is four hours of nonsense.
    """
    timer.__enter__()
    try:
        return await coroutine
    finally:
        timer.__exit__(None, None, None)


# A rate limit on the resolver, which is the one public endpoint that costs us a
# round trip to somebody else's service. Free and unauthenticated, a single
# unknown person could otherwise drive it all day. Counting by the caller's own
# prefix -- not by the proxy -- so a forged header cannot buy extra calls.
#
# In-process and fixed-window, which is enough for a single-worker guard against
# a script and useless against a distributed one. It is a speed bump, not a
# defence, and is described that way rather than as protection.
RESOLVE_RATE_LIMIT = _env_int("RESOLVE_RATE_LIMIT", 30)
RESOLVE_RATE_WINDOW_SECONDS = _env_int("RESOLVE_RATE_WINDOW_SECONDS", 60)
_resolve_hits: dict[str, list[float]] = {}
_resolve_lock = threading.Lock()


def _rate_limit_resolve(client: Optional[str]) -> None:
    """Refuse the caller who is asking too often, and say when they may retry."""
    key = client or "unknown"
    now = time.time()
    with _resolve_lock:
        recent = [t for t in _resolve_hits.get(key, []) if now - t < RESOLVE_RATE_WINDOW_SECONDS]
        if len(recent) >= RESOLVE_RATE_LIMIT:
            retry = max(1, int(RESOLVE_RATE_WINDOW_SECONDS - (now - recent[0]))) if recent else RESOLVE_RATE_WINDOW_SECONDS
            raise HTTPException(
                status_code=429,
                detail=f"too many lookups; try again in {retry} seconds",
                headers={"Retry-After": str(retry)})
        recent.append(now)
        _resolve_hits[key] = recent
        # Bound the table so a long-running process cannot accumulate a key per
        # address that ever called.
        if len(_resolve_hits) > 4096:
            for stale in [k for k, v in _resolve_hits.items()
                          if not v or now - v[-1] > RESOLVE_RATE_WINDOW_SECONDS]:
                _resolve_hits.pop(stale, None)


def _client_host(http_request) -> Optional[str]:
    """The caller's address, not the proxy's.

    The Compose file binds the API to loopback and Nginx is the only thing that can
    reach it, so ``request.client.host`` is the proxy and is useless for rate
    limiting or for noticing scraping. Nginx writes the client it believes into
    ``X-Real-IP`` after applying its real-IP module, so that header is read and
    nothing else. The previous code walked ``X-Forwarded-For`` from the left,
    which is the one address in the chain the client controls: a forged header
    bought unlimited resolve calls and a false usage prefix.

    This is safe only while the API stays loopback-bound. If the port is ever
    exposed, this must stop trusting the header.
    """
    try:
        client = getattr(http_request, "client", None)
        peer = client.host if client else None
    except Exception:  # noqa: BLE001
        return None
    if not peer:
        return None
    if not _is_trusted_proxy(peer):
        return peer
    try:
        candidate = (http_request.headers.get("x-real-ip") or "").strip()
    except Exception:  # noqa: BLE001
        candidate = ""
    if candidate:
        try:
            parsed = ipaddress.ip_address(candidate)
        except ValueError:
            parsed = None
        if parsed is not None and not parsed.is_unspecified and not parsed.is_multicast:
            return str(parsed)

    # Nginx writes X-Real-IP; older deployments or local reverse proxies may
    # only set X-Forwarded-For. Read it right-to-left, skipping our own proxies,
    # so a forged leftmost value cannot name the caller.
    try:
        forwarded = http_request.headers.get("x-forwarded-for", "") or ""
    except Exception:  # noqa: BLE001
        return peer
    for raw in reversed([part.strip() for part in str(forwarded).split(",") if part.strip()]):
        if _is_trusted_proxy(raw):
            continue
        try:
            parsed = ipaddress.ip_address(raw)
        except ValueError:
            continue
        if not parsed.is_unspecified and not parsed.is_multicast:
            return str(parsed)
    return peer


# A small fixed-window limiter for the cheap, unauthenticated write paths
# (registration, login, lead capture, job submission). The resolver has its own
# because it also reports a retry time. In-process, so it is a speed bump rather
# than a distributed defence, and described as such.
_RATE_LOCK = threading.Lock()
_RATE_HITS: dict[str, dict[str, list[float]]] = {}


def _rate_limit(bucket: str, client: Optional[str], limit: int,
                window_seconds: int) -> None:
    now = time.time()
    key = client or "unknown"
    with _RATE_LOCK:
        hits = _RATE_HITS.setdefault(bucket, {})
        recent = [t for t in hits.get(key, []) if now - t < window_seconds]
        if len(recent) >= limit:
            retry = max(1, int(window_seconds - (now - recent[0]))) if recent else window_seconds
            raise HTTPException(
                status_code=429,
                detail=f"too many requests; try again in {retry} seconds",
                headers={"Retry-After": str(retry)})
        recent.append(now)
        hits[key] = recent
        if len(hits) > 4096:
            for stale in [k for k, v in hits.items()
                          if not v or now - v[-1] > window_seconds]:
                hits.pop(stale, None)


def _emit_usage_event(*, requested, outcomes, module_ms, request_timer, http_request,
                      area_km2, ndvi_stats) -> None:
    """Record what this request did, never what land it was about.

    The event builder takes no geometry and the area is reduced to a band here, so
    there is no path by which a submitted polygon could reach the log. Anything
    unexpected is swallowed: analytics must not be able to fail a request that has
    already succeeded.
    """
    try:
        if not usage.analytics_enabled(http_request):
            return
        request_timer.__exit__(None, None, None)
        sensor = None
        if isinstance(ndvi_stats, dict):
            sensor = (ndvi_stats.get("sensor") or {}).get("id")
        usage.emit(usage.build_event(
            datasets_requested=requested,
            outcomes=outcomes,
            duration_ms=module_ms,
            total_ms=getattr(request_timer, "elapsed_ms", None),
            area_km2=area_km2,
            client_address=_client_host(http_request),
            sensor=sensor,
        ))
    except Exception:  # noqa: BLE001
        pass


def _requested_datasets(value: Optional[str]) -> set[str]:
    """Parse the existing comma-separated frontend selector safely."""
    if value is None:
        # Derived, not hard-coded: a literal default drifted out of step with
        # AVAILABLE_DATASETS when rainfall was added.
        return set(AVAILABLE_DATASETS)
    requested = {name.strip().lower() for name in value.split(",") if name.strip()}
    if not requested:
        raise HTTPException(
            status_code=422,
            detail="At least one dataset must be selected",
        )
    unknown = requested - AVAILABLE_DATASETS
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported datasets: {', '.join(sorted(unknown))}",
        )
    return requested


def _resolve_landcover_year(start: Optional[str] = None,
                            end: Optional[str] = None) -> int:
    """The landcover year for a request, honoring a window end date.

    The latest published `io-lulc-annual-v02` year is `extent.upper-1` (2023)
    and a year can only be read if it falls inside the extent. A window end
    that goes past the extent resolves to the extent max (2023), not to the
    window end (which may be 2025 or 2026 — there is no map for yet). `start`
    never pushes the result newer than the latest published year.
    """
    try:
        catalog = pystac_client.Client.open(STAC_URL)
        coll = catalog.get_collection("io-lulc-annual-v02")
        upper = (coll.extent.temporal.intervals[0][1] or "")[:4]
        lower = (coll.extent.temporal.intervals[0][0] or "")[:4]
        latest = int(upper) - 1 if upper.isdigit() else 2023
        earliest = int(lower) if lower.isdigit() else 2017
    except Exception:
        latest, earliest = 2023, 2017
    if end:
        try:
            latest = min(latest, int(end[:4]))
        except ValueError:
            pass
    # Earliest-year floor: a window that starts before the collection exists
    # must not surface a year with no tiles. Only raise to the earliest year,
    # never to a start year newer than the latest published year.
    if start:
        try:
            latest = max(latest, min(int(start[:4]), latest))
        except ValueError:
            pass
    return min(earliest, max(earliest, latest)) if latest < earliest else latest


async def _find_core_assets(
    bbox: list[float],
    *,
    need_dem: bool,
    need_landcover: bool,
    landcover_year: Optional[int] = None,
    window_start: Optional[str] = None,
    window_end: Optional[str] = None,
) -> dict[str, list[str]]:
    """Collect every source tile that intersects the AOI; signing happens on read.

    Returning a single tile (limit=1) silently analysed 3% of a multi-tile
    bounding box. Zonal statistics are accumulated per tile instead.
    """
    def _landcover_for_year(catalog, year: int) -> list[str]:
        """Hrefs for exactly one LULC year, dropping the overlapping prior-year item.

        The collection publishes `datetime: null` with `end_datetime=<next>-01-01`,
        so a STAC date filter `datetime=<N>-01-01/<N>-12-31` returns *both*
        `tile-N` and `tile-(N-1)`. We keep only the item whose id ends `-{year}`.
        A 2023 request returns tiles ending `-2023` and drops the `-2022` that
        the overlapping `end_datetime` pulled in.
        """
        suffix = f"-{year}"
        search = catalog.search(
            collections=["io-lulc-annual-v02"],
            bbox=bbox,
            datetime=f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z",
            limit=MAX_SOURCE_TILES,
            max_items=MAX_SOURCE_TILES,
        )
        hrefs = []
        seen_years: set[int] = set()
        for item in search.items():
            if not item.id.endswith(suffix):
                continue
            try:
                year_in_id = int(suffix[1:])
            except ValueError:
                continue
            if year_in_id != year:
                continue
            seen_years.add(year_in_id)
            asset = item.assets["data"]
            hrefs.append(asset.href)
        # If the filter matched nothing (e.g. a tile id without a year suffix
        # in a future release), fall back to the STAC result itself rather
        # than returning empty and letting the 400 surface.
        if not hrefs and seen_years == set():
            for item in search.items():
                asset = item.assets["data"]
                hrefs.append(asset.href)
        return hrefs

    def search() -> dict[str, list[str]]:
        catalog = pystac_client.Client.open(STAC_URL)
        assets: dict[str, list[str]] = {}
        for name, collection, asset, needed, label in (
            ("dem", "cop-dem-glo-30", "data", need_dem, "elevation"),
        ):
            if not needed:
                continue
            items = list(
                catalog.search(
                    collections=[collection],
                    bbox=bbox,
                    limit=MAX_SOURCE_TILES,
                    max_items=MAX_SOURCE_TILES,
                ).items()
            )
            hrefs = [item.assets[asset].href for item in items if asset in item.assets]
            if not hrefs:
                raise HTTPException(
                    status_code=400,
                    detail=f"No {label} data available for this area",
                )
            assets[name] = hrefs
        if need_landcover:
            year = landcover_year or _resolve_landcover_year(start=window_start, end=window_end)
            hrefs = _landcover_for_year(catalog, year)
            if not hrefs:
                raise HTTPException(
                    status_code=400,
                    detail=f"No land-cover data available for this area in {year}",
                )
            assets["landcover"] = hrefs
            assets["_landcover_year"] = year
        return assets

    try:
        return await asyncio.to_thread(search)
    except HTTPException:
        raise
    except (KeyError, IndexError) as exc:
        raise HTTPException(status_code=502, detail="A required raster asset was unavailable") from exc


@app.post("/generate-context", response_model=ContextResponse, response_model_exclude_none=True)
async def generate_context(
    request: GeoJSONRequest,
    http_request: Request = None,
    include_ndvi: bool = True,
    datasets: Optional[str] = None,
    sensor: str = "auto",
    window_days: int = 90,
    window_start: Optional[str] = None,
    window_end: Optional[str] = None,
):
    # A malformed or inverted window is a client error, not a missing result.
    # Left to the vegetation module it degrades to "unavailable", which tells an
    # API caller the area has no data when the truth is the request was wrong.
    try:
        requested_window_start, requested_window_end = _resolve_window(
            window_start, window_end, window_days
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    request_timer = usage.Timer()
    request_timer.__enter__()
    module_ms: dict[str, int] = {}
    try:
        requested = _requested_datasets(datasets)
        aoi = await asyncio.to_thread(validate_aoi, request.geojson)
        # The map needs a short address for this outline. A 73 KB MultiPolygon
        # in even one tile URL is over nginx's and Cloudflare's request-URI
        # limits, so the outline is stored under its hash and every layer uses
        # area_key= instead of geom=.
        import areacache
        area_key = await asyncio.to_thread(
            areacache.save, aoi["feature"]["geometry"], aoi["bbox"])
        geojson = aoi["feature"]
        geom = geojson["geometry"]
        bbox = aoi["bbox"]

        core_assets = await asyncio.wait_for(
            _find_core_assets(
                bbox,
                need_dem="dem" in requested,
                need_landcover=("landcover" in requested or "landcover_history" in requested),
                landcover_year=request.landcover_year,
                window_start=requested_window_start,
                window_end=requested_window_end,
            ),
            timeout=ASSET_SEARCH_SECONDS,
        )

        raster_tasks: dict[str, Any] = {}
        landcover_over_limit: Optional[dict] = None
        from indicators import resolution_for

        dem_resolution = resolution_for(aoi["bbox_area_km2"], "dem")[0]
        if "dem" in core_assets:
            raster_tasks["dem"] = run_blocking(
                compute_raster_stats, core_assets["dem"], geojson,
                resolution_m=dem_resolution)
        if "landcover" in core_assets:
            if aoi["bbox_area_km2"] > MAX_LANDCOVER_BBOX_KM2:
                # Land cover is the one module whose memory grows with area, so it
                # reports an explicit skip instead of risking the whole request.
                landcover_over_limit = {
                    # The contract's declared status, which nothing used to emit.
                    # A caller switching on it got a silent miss and fell through
                    # to a generic error, which is how "too large" and "it broke"
                    # looked alike.
                    "status": "area_exceeded",
                    "error": "landcover_area_exceeded",
                    "bbox_area_km2": round(aoi["bbox_area_km2"], 2),
                    "limit_km2": MAX_LANDCOVER_BBOX_KM2,
                }
            else:
                landcover_year = core_assets.get("_landcover_year") if isinstance(core_assets.get("_landcover_year"), int) else request.landcover_year
                raster_tasks["landcover"] = run_blocking(
                    compute_landcover_percentages,
                    core_assets["landcover"],
                    geojson,
                    year=landcover_year,
                )
        raster_timer = usage.Timer()
        raster_timer.__enter__()
        # RASTER_TIMEOUT_SECONDS (90s) covers STAC search + token fetch and
        # the raster reads themselves. The previous wiring used the 30s search
        # budget here, which timed out a healthy dem,landcover,ndvi,rainfall
        # Describe even on a 0.9 km2 polygon.
        try:
            raster_values = await asyncio.wait_for(
                asyncio.gather(*raster_tasks.values()),
                timeout=RASTER_TIMEOUT_SECONDS,
            ) if raster_tasks else []
        except asyncio.TimeoutError:
            raster_timer.__exit__(None, None, None)
            raise HTTPException(status_code=504, detail="Raster processing timed out; try a smaller area")
        except MemoryError:
            raster_timer.__exit__(None, None, None)
            raise HTTPException(status_code=507, detail="Raster processing exceeded available memory")
        raster_timer.__exit__(None, None, None)
        if raster_timer.elapsed_ms is not None:
            for name in raster_tasks:
                module_ms[name] = raster_timer.elapsed_ms
        raster_results = dict(zip(raster_tasks.keys(), raster_values))

        dem = interpret_terrain(raster_results["dem"]) if "dem" in raster_results else None
        landcover = raster_results.get("landcover", landcover_over_limit)

        # Both DEM tiles are unsigned hrefs at rest; signing happens on read.
        # Include them so the client can draw overlays (IDs of the tiles covering
        # the AOI). Signed URLs are safe to ship: they are what the backend reads,
        # and the SAS signature lives in the URL.
        tiles_dem = list(core_assets.get("dem") or [])
        tiles_landcover = list(core_assets.get("landcover") or [])
        if isinstance(dem, dict):
            dem["tiles"] = tiles_dem
        if isinstance(landcover, dict):
            landcover["tiles"] = tiles_landcover

        ndvi_stats = None
        if include_ndvi and "ndvi" in requested:
            vegetation_timer = usage.Timer()
            # The sync path computes the composite in memory; write it as a tiled
            # COG so the same map layer works here as offline. The path is derived
            # from the geometry hash, never from client input.
            sync_key = rainfall_hash(geom)
            ndvi_cog_path = f"/app/.rainfall-cache/tiles/sync/{sync_key}/ndvi.tif"
            ndvi_stats = await _timed(vegetation_timer, compute_vegetation_index(
                bbox=bbox,
                geojson_geom=geom,
                max_area_km2=MAX_SYNC_BBOX_KM2,
                max_scenes=MAX_PC_SCENES,
                resolution_m=20,
                sensor_id=sensor,
                window_days=window_days,
                start=window_start,
                end=window_end,
                cog_path=ndvi_cog_path,
            ))
            if isinstance(ndvi_stats, dict) and ndvi_stats.get("status") == "ok":
                ndvi_stats["sync_key"] = sync_key
            module_ms["ndvi"] = vegetation_timer.elapsed_ms

        # Rainfall is read from a precomputed cache. A single ERA5 grid cell takes
        # about 20 seconds to read, which is longer than a whole request, so the
        # request path never computes it. See rainfall.py.
        rainfall_context = None
        if "rainfall" in requested:
            import rainfall

            # The cache read is local when warm but can become an S3 fetch; it
            # must not run on the event loop for the same reason the scene search
            # does not. A timeout degrades this module rather than the request.
            try:
                rainfall_context = await asyncio.wait_for(
                    asyncio.to_thread(
                        rainfall.cached_context, geom,
                        product=request.product,
                        window_start=requested_window_start,
                        window_end=requested_window_end),
                    timeout=ASSET_SEARCH_SECONDS,
                )
            except asyncio.TimeoutError:
                rainfall_context = {
                    "status": "unavailable",
                    "error": "rainfall_read_timeout",
                    "message": "The precomputed rainfall series did not load in time.",
                }

        # Get country
        location = await location_context_from_centroid(geom)
        country = location["country"]

        # Artefact write-through: the PDF report is composed from stored
        # artefacts, but the synchronous modules above only returned their
        # payloads in this response. Without writing them, a downloaded PDF
        # for a fresh area silently lost its DEM and land-cover layers while
        # the JSON kept them -- two different deliverables for one purchase.
        _area_label = (
            ((geojson.get("properties") or {}).get("name") if isinstance(geojson, dict) else None)
            or ", ".join(p for p in (location.get("admin2"), location.get("admin1"), country) if p)
            or "Study area"
        )
        try:
            _written_at = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
            for _indicator, _payload in (("dem", dem), ("landcover", landcover), ("ndvi", ndvi_stats)):
                if _module_ok(_payload):
                    _copy = dict(_payload)
                    _copy["_artefact_written_at"] = _written_at
                    _copy["label"] = _area_label
                    _copy.setdefault("geometry", geom)
                    # Raw payloads carry neither their source name nor the
                    # resolution actually read; the evidence table in the PDF
                    # would show dashes for both. Fill from the registry and
                    # the resolutions applied above.
                    _product = registry.get(_indicator)
                    if _product is not None:
                        _copy.setdefault("source", _product.source)
                    _copy.setdefault(
                        "resolution_m",
                        {"dem": dem_resolution, "landcover": 10.0}.get(_indicator))
                    await asyncio.to_thread(jobs.write_artefact, area_key, _indicator, _copy)
        except Exception as exc:  # noqa: BLE001 - a failed write must not fail the reading
            logger.debug("artefact write-through failed: %s", type(exc).__name__)

        # Rainfall is cache-only on the request path (see above), so a fresh
        # area arrives not_computed. Queue the series now instead of leaving
        # the customer to discover the second step: the pack completes
        # offline and the next read (or watch refresh) picks it up.
        if (
            "rainfall" in requested
            and isinstance(rainfall_context, dict)
            and rainfall_context.get("status") not in (None, "ok")
        ):
            try:
                _job = await asyncio.to_thread(
                    jobs.submit, geom,
                    indicator="rainfall",
                    start=requested_window_start or "2010-01-01",
                    end=requested_window_end,
                    label=_area_label,
                    product=request.product,
                )
                if isinstance(_job, dict) and _job.get("state") in ("pending", "running", "rejected"):
                    rainfall_context = dict(rainfall_context)
                    rainfall_context["queued"] = {
                        "state": _job.get("state"),
                        "reason": _job.get("reason"),
                    }
            except Exception as exc:  # noqa: BLE001 - queueing is best-effort
                logger.debug("rainfall auto-submit failed: %s", type(exc).__name__)

        # Extract scene metadata for provenance
        scene_dates = {}
        scene_ids = {}
        if ndvi_stats:
            if "scene_dates" in ndvi_stats:
                scene_dates["ndvi_composite"] = ", ".join(ndvi_stats["scene_dates"])
            if "scene_ids" in ndvi_stats:
                scene_ids["ndvi_composite"] = ", ".join(ndvi_stats["scene_ids"])

        _emit_usage_event(
            requested=requested,
            outcomes={"dem": dem, "landcover": landcover,
                      "ndvi": ndvi_stats, "rainfall": rainfall_context},
            module_ms=module_ms,
            request_timer=request_timer,
            http_request=http_request,
            area_km2=aoi["bbox_area_km2"],
            ndvi_stats=ndvi_stats,
        )
        # A single structured line per request. The audit that found this
        # outage used health-check gaps because there was no latency log; this
        # makes slow requests visible directly, without logging geometry.
        if request_timer.elapsed_ms is None:
            request_timer.__exit__(None, None, None)
        logger.info(
            "generate-context datasets=%s area_km2=%.1f modules_ms=%s total_ms=%s",
            ",".join(sorted(requested)),
            aoi["bbox_area_km2"],
            ",".join(f"{name}:{ms}" for name, ms in sorted(module_ms.items())),
            request_timer.elapsed_ms,
        )
        if (request_timer.elapsed_ms or 0) > 30_000:
            logger.warning(
                "slow generate-context datasets=%s area_km2=%.1f total_ms=%s",
                ",".join(sorted(requested)), aoi["bbox_area_km2"],
                request_timer.elapsed_ms)
        # Build a uniform list of Measure dicts via measure.py, so the client
        # has one shape to render regardless of which products answered.
        # Each Measure carries value, units, evidence, extent, observed_through
        # (required for dynamic products) and caveats -- all derived from the
        # registry, not restated per call site.
        # Land-cover history is computed by the offline pipeline, not inline.
        # Surface the stored artefact (or an explicit not_computed) under its
        # own key instead of leaving requested-dataset callers to guess why
        # the key they asked for is missing from the summary entirely.
        _history_payload = None
        if "landcover_history" in requested:
            try:
                _history_artefact = jobs.read_artefact(area_key, "landcover_history")
            except Exception:  # noqa: BLE001 - a missing artefact is a stub, not a failure
                _history_artefact = None
            if isinstance(_history_artefact, dict) and _history_artefact.get("status") == "ok":
                _history_payload = _public_module(with_evidence(
                    "landcover_history", dict(_history_artefact),
                    method="annual land-cover classes and cell-by-cell change"))
            else:
                _history_payload = _public_module(with_evidence(
                    "landcover_history",
                    {"status": "not_computed",
                     "message": "Land-cover history for this area has not been computed yet; it is read from the offline pipeline."},
                    method="annual land-cover classes and cell-by-cell change"))
        measures = _build_measures(
            dem, landcover, rainfall_context, round(aoi["bbox_area_km2"], 2))
        summary = {
            # The same boundary as /context and /rainfall: the reading carries
            # numbers and evidence, never the server-side artefact path it was
            # read from. The rectangle path used to return ndvi.tile_path as an
            # absolute container path.
            "dem": _public_module(_with_dem_evidence(dem)),
            "ndvi": _public_module(_with_vegetation_evidence(ndvi_stats)),
            "landcover": _public_module(_with_landcover_evidence(landcover)),
            "landcover_history": _history_payload,
            # The resolution actually read, next to the one asked for. The
            # contract has declared this field since it was added and only the
            # worker populated it, so a synchronous caller had no way to tell a
            # 20 m composite from a 250 m one. Both readers take native
            # resolution today, which is also what makes the numbers equal.
            "applied_resolution_m": {
                "dem": dem_resolution,
                "landcover": 10.0,
                "ndvi": (ndvi_stats or {}).get("resolution_m"),
            },
            "rainfall": _with_rainfall_evidence(
                rainfall_context, product=request.product),
            "country": country,
            # The administrative chain, as specific as the boundary service can
            # say: country, region (ADM1), district (ADM2). A country name alone
            # names a continent-sized unit; these name the place.
            "admin": {
                "country": location["country"],
                "admin1": location["admin1"],
                "admin2": location["admin2"],
            },
            "scene_dates": scene_dates,
            "scene_ids": scene_ids,
            "analysis": {
                "bbox_area_km2": round(aoi["bbox_area_km2"], 2),
                # The box, so a client can ask the boundary service what this
                # outline sits inside without re-deriving the same geometry. The
                # area was published without it, which meant the question could
                # only be answered by measuring it again in the browser.
                "bbox": [round(v, 6) for v in aoi["bbox"]],
                "datasets": sorted(requested),
                "app_version": APP_VERSION,
                "mode": "synchronous",
                # Stable short address for tiles; the geometry itself stays
                # out of the response and out of the URL.
                "area_key": area_key,
            },
            "measures": measures if measures else None,
            "confidence": _confidence(geom, requested, dem, landcover, ndvi_stats, rainfall_context),
            "caveats": _caveats(aoi, dem, landcover, ndvi_stats, rainfall_context),
        }
        # Validating here means a change to a producer that breaks the contract
        # fails the request loudly, rather than shipping a shape nobody declared.
        # exclude_none, so a module that was not requested is absent rather than a
        # field of nulls the caller has to read past.
        return ContextResponse(summary=summary).model_dump(exclude_none=True, exclude_defaults=False)

    except HTTPException:
        raise
    except Exception as e:
        # Never echo the raw exception: it routinely carries signed asset URLs.
        logger.error("CRITICAL ERROR in /generate-context: %s - %s", type(e).__name__, str(e)[:200])
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Processing failed; please retry shortly")

# --------------------------------------------------
# EVIDENCE AND CAVEATS
# --------------------------------------------------
# A number without a stated kind is an assertion pretending to be a measurement.
# The distinction that matters most here is rainfall: ERA5 is a reanalysis, a model
# output that assimilates observations, and not a gauge reading even though it
# arrives looking like any other number.

def _evidence(status, source, method, note=None, **extra):
    return {"status": status, "source": source, "method": method, "note": note, **extra}


# Ordered: the first present key explains a failure most specifically, and a
# machine reason beats a restated status. "no_precomputed_series" tells a reader
# what to do; "status not_computed" only tells them what happened.
_FAILURE_KEYS = ("error", "warning", "reason", "message")
_OK_STATUSES = ("ok", "computed", "ready")


def with_evidence(product_key: str, payload: Optional[dict], *,
                  source: Optional[str] = None,
                  method: Optional[str] = None) -> Optional[dict]:
    """Attach the evidence block to any product payload, from the registry.

    The four bespoke wrappers this replaces each decided on their own what counts
    as success, and each was only ever called from one place -- so ``/rainfall``
    and every worker artefact shipped without an evidence block while
    ``contract.py`` declared one required. One function, called from every path,
    cannot be forgotten at the next one.
    """
    import registry

    if payload is None:
        return None
    product = registry.get(product_key)
    declared_status = payload.get("status")

    failure = next((payload[k] for k in _FAILURE_KEYS if payload.get(k)), None)
    if failure is None and declared_status not in (None, *_OK_STATUSES):
        failure = f"status {declared_status}"
    ok = failure is None

    # The note is the one line a reader is most likely to actually read, so it is
    # the product's leading caveat rather than a separate string. That removes
    # four copies of the same sentences that could drift from the registry.
    note = (product.caveats[0] if product and product.caveats else None) if ok else str(failure)

    # A payload that produced no number is unconfirmed whatever the product's
    # declared class is. Reporting "modelled" beside a series that does not exist
    # is the failure this block exists to prevent.
    evidence = _evidence(
        (product.evidence if product else "unconfirmed") if ok else "unconfirmed",
        source or (product.source if product else None),
        method,
        note=note,
        doi=payload.get("doi") or (product.doi if product else None),
        license=payload.get("license"),
        retrieved=payload.get("retrieved"),
    )
    if product is not None:
        evidence["caveats"] = list(product.caveats)
    return {**payload, "status": declared_status or ("ok" if ok else "error"),
            "evidence": evidence}


def _with_dem_evidence(dem):
    return with_evidence("dem", dem, method="area mean of 30 m surface elevation")


def _with_landcover_evidence(landcover):
    return with_evidence("landcover", landcover,
                         method="area share of 10 m land-cover classes")


def _with_vegetation_evidence(result):
    # The one wrapper that still has something to say the registry does not: which
    # sensor the ladder actually picked. Everything else -- the class, the
    # caveats, the failure path -- comes from the registry.
    if result is None:
        return None
    sensor = (result.get("sensor") or {}).get("label") or "a satellite source"
    return with_evidence(
        "ndvi" if "series" not in result else "vegetation_series", result,
        source=sensor,
        method=result.get("method") or "median NDVI composite")


def _with_rainfall_evidence(result, product: str = "rainfall"):
    """Evidence for a precipitation series, whichever product produced it.

    The product is named because the two differ in class: ERA5 is modelled and
    CHIRPS is a satellite-gauge blend. Labelling a CHIRPS series "modelled"
    understates it, and the label is the one thing a reader has to go on.
    """
    if result is None:
        return None
    import registry
    result = dict(result)
    result["product"] = product
    return with_evidence(
        product, result, source=((registry.get(product).source if registry.get(product) else None) or result.get("source")),
        method="monthly totals against the 1991-2020 normal")


def _module_ok(payload) -> bool:
    """Did this module produce usable values? Raw producer payloads often
    carry no ``status`` at all -- the contract model defaults it to ``ok``
    on the way out -- so requiring an explicit ``status == "ok"`` misgrades
    every DEM and land-cover read. A missing status with real values counts
    as ok; any declared failure status or error does not."""
    if not isinstance(payload, dict) or not payload:
        return False
    if payload.get("error"):
        return False
    status = payload.get("status")
    if status is None:
        return any(payload.get(k) is not None for k in
                   ("mean", "classes", "series", "valid_pixel_count", "dominant_class"))
    return status == "ok"


def _confidence(geom, requested, dem, landcover, ndvi, rain):
    """Server-side confidence rows + verdict, mirroring the client's rules.

    Confidence used to exist only in the browser, so API and partner-manifest
    customers -- the tiers pricing promises grades to -- received none. The
    summary now carries it; the UI may still derive its own for display.
    """
    import quality

    rows = []

    def add(label, payload, high=True, extra=()):
        reasons = list(extra)
        if not _module_ok(payload):
            reason = (
                (payload or {}).get("warning") or (payload or {}).get("caveat")
                or (payload or {}).get("message") or "No usable result for this source."
            )
            rows.append({"label": label, "grade": "low", "reasons": [reason]})
            return
        if payload.get("warning"):
            reasons.append(payload["warning"])
        if payload.get("caveat"):
            reasons.append(payload["caveat"])
        rows.append({
            "label": label,
            "grade": "high" if high and not reasons else "medium",
            "reasons": reasons or ["Source returned a complete result for the selected window."],
        })

    try:
        q = quality.aoi_quality(geom)
        rows.append({
            "label": "Boundary",
            "grade": "high" if q.get("valid") else "low",
            "reasons": (
                [f"Valid polygon with {q.get('vertices')} vertices."]
                if q.get("valid") else (q.get("reasons") or ["Boundary did not pass validation."])
            ),
        })
    except Exception:  # noqa: BLE001 - confidence must never fail the reading
        pass
    if "dem" in requested:
        add("Elevation", dem, True,
            ("Elevation extrema are flagged as outliers.",) if isinstance(dem, dict) and (dem.get("min_is_outlier") or dem.get("max_is_outlier")) else ())
    if "landcover" in requested:
        coarse = isinstance(landcover, dict) and (landcover.get("resolution_m") or 10) > 30
        add("Land cover", landcover, not coarse,
            (f"Resolution is {landcover.get('resolution_m')} m.",) if coarse else ())
    if "ndvi" in requested:
        add("Vegetation", ndvi, True)
    if "rainfall" in requested:
        months = len((rain or {}).get("series") or []) if isinstance(rain, dict) else 0
        add("Rainfall", rain, months >= 10,
            (f"Only {months} months are available in this window.",) if 0 < months < 10 else ())
    core_missing = [
        label for label in ("Elevation", "Land cover", "Vegetation", "Rainfall")
        if any(r["label"] == label and r["grade"] == "low" for r in rows)
    ]
    if core_missing:
        verdict, verdict_label = "not_yet_defensible", "Not yet defensible"
    elif any(r["grade"] != "high" for r in rows):
        verdict, verdict_label = "defensible_with_caveats", "Defensible with caveats"
    else:
        verdict, verdict_label = "defensible", "Defensible"
    return {"rows": rows, "verdict": verdict, "label": verdict_label}


def _caveats(aoi, dem, landcover, ndvi, rain):
    """Everything a reader should know before relying on the numbers above.

    The habit borrowed from a source worth copying: say where the data stops and
    what was left out, rather than letting a gap look like an absence.
    """
    notes = []
    repaired = (aoi.get("feature", {}).get("properties") or {}).get("geometry_repaired")
    if repaired:
        notes.append(f"Study-area boundary was modified: {repaired}.")
    for name, module in (("Elevation", dem), ("Land cover", landcover),
                         ("Vegetation", ndvi), ("Rainfall", rain)):
        if not isinstance(module, dict):
            continue
        reason = module.get("error") or module.get("reason")
        if reason:
            notes.append(f"{name}: unavailable ({reason}).")
        warning = module.get("warning")
        if warning:
            notes.append(f"{name}: {warning}")
        if module.get("suspect_months"):
            notes.append(
                f"Rainfall: {len(module['suspect_months'])} month(s) reported near-zero "
                "totals and are worth review."
            )
    if isinstance(dem, dict):
        zero_fraction = dem.get("zero_fraction")
        if isinstance(zero_fraction, (int, float)) and zero_fraction > 0.05:
            notes.append(
                f"Elevation: {zero_fraction * 100:.0f}% of the source pixels were "
                "0 m void/water and were excluded; the terrain is based on the "
                "remaining land."
            )
        terrain_products = dem.get("terrain") or {}
        if terrain_products.get("slope_mean_deg") is not None:
            notes.append(
                "Terrain: slope, aspect and ruggedness are modelled from the 30 m "
                "Copernicus DEM (about 4 m vertical accuracy). That grid cannot "
                "resolve a gully, cut slope or stockpile edge; use it to screen "
                "and describe, not to certify site stability. Aspect is only "
                "named where at least 1% of the area is steeper than 2°."
            )
    if isinstance(rain, dict) and rain.get("status") == "ok":
        series = rain.get("series") or []
        window = rain.get("window") or {}
        last = series[-1].get("month") if series else None
        if last:
            notes.append(f"Rainfall series ends {last}.")
        if last and window.get("end") and last[:7] != window["end"][:7]:
            notes.append(
                f"The rainfall total covers {len(series)} month(s) to {last}, "
                "not the full requested window."
            )
    return notes


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "GeoContext Generator API",
        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        "version": APP_VERSION,
    }


# --------------------------------------------------
# ENRICHMENT PIPELINE
# --------------------------------------------------
@app.post("/v1/enrich", response_model=EnrichResponse)
def enrich_observations(request: EnrichRequest) -> EnrichResponse:
    """Join field observations to the AOI evidence.

    This is the pipeline's core. A connector (CSV, GeoJSON, ArcGIS, EarthRanger,
    COPA) produces observations; this attaches elevation, land cover, NDVI and
    rainfall so the record can be defended. It is deliberately independent of
    the connector and of the niche view, so every source feeds one record shape.
    """
    records = enrich.enrich_records(request, _ndvi_tile_for(request))
    point_samples = sum(
        1 for record in records
        if record.elevation_m is not None or record.landcover_code is not None
    )
    return EnrichResponse(
        records=records,
        sampled=len(records),
        point_samples=point_samples,
    )


def _ndvi_tile_for(request: EnrichRequest) -> Optional[str]:
    """Resolve the NDVI COG from a server-side key, never a client path.

    Offline readings store the composite path in the NDVI artefact; synchronous
    readings write it under the geometry hash. Both are addressed by a 32-hex key
    so the caller cannot point the sampler at an arbitrary file.
    """
    if request.ndvi_cache_key:
        if not re.fullmatch(r"[0-9a-f]{32}", request.ndvi_cache_key):
            raise HTTPException(status_code=422, detail="ndvi_cache_key must be 32 hex characters")
        artefact = jobs.read_artefact(request.ndvi_cache_key, "ndvi")
        return (artefact or {}).get("tile_path")
    if request.ndvi_sync_key:
        if not re.fullmatch(r"[0-9a-f]{32}", request.ndvi_sync_key):
            raise HTTPException(status_code=422, detail="ndvi_sync_key must be 32 hex characters")
        candidate = f"/app/.rainfall-cache/tiles/sync/{request.ndvi_sync_key}/ndvi.tif"
        return candidate if os.path.exists(candidate) else None
    return None


# --------------------------------------------------
# PROJECTS AND CONNECTORS
# --------------------------------------------------
@app.post("/v1/projects", response_model=Project)
def create_project(payload: ProjectCreate,
                   authorization: Optional[str] = Header(None),
                   http_request: Request = None) -> dict:
    """Save a pipeline configuration: one AOI, one window, N connectors.

    Requires a workspace account, and the project is scoped to that organisation.
    The API used to accept this anonymously, which made every project -- and the
    connector tokens stored on it -- listable and writable by anyone.
    """
    user = _workspace_user(authorization)
    _rate_limit("project_create", _client_host(http_request), 30, 60)
    project = projects.create(payload, org_id=user["org"]["id"])
    return projects.view(project)


@app.get("/v1/report/{cache_key}.pdf")
async def reading_report(cache_key: str, window_start: Optional[str] = None,
                         window_end: Optional[str] = None,
                         product: str = "rainfall"):
    """A branded, reproducible PDF composed from the stored artefacts."""
    if not re.fullmatch(r"[0-9a-f]{32}", cache_key or ""):
        raise HTTPException(status_code=422, detail="cache_key must be 32 hex characters")
    import report

    try:
        pdf = await asyncio.to_thread(
            report.build_pdf, cache_key, window_start, window_end, product,
        )
    except Exception as exc:  # noqa: BLE001 - surface a useful report failure
        logger.exception("report generation failed: %s", exc)
        raise HTTPException(status_code=503, detail="the report could not be generated") from exc
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="geocontextualize-{cache_key[:8]}.pdf"',
            "Cache-Control": "private, max-age=60",
        },
    )


@app.get("/v1/alerts/{cache_key}")
async def area_alerts(cache_key: str):
    """Current monitoring rules for one area, including vegetation and land cover."""
    if not re.fullmatch(r"[0-9a-f]{32}", cache_key or ""):
        raise HTTPException(status_code=422, detail="cache_key must be 32 hex characters")
    import alerts
    import notify

    payload = alerts.load_series(cache_key)
    breaches = []
    if payload is not None:
        breaches += alerts.evaluate(cache_key, payload)
    breaches += alerts.evaluate_ecosystem(cache_key)
    state = alerts.read_state()
    episodes = [
        {"rule": signature.rsplit(":", 1)[-1], **episode}
        for signature, episode in (state.get("episodes") or {}).items()
        if signature.startswith(f"{cache_key}:")
    ]
    return {
        "status": "ok",
        "breaches": breaches,
        "episodes": episodes,
        "rules": alerts.rules(),
        "delivery": {
            "email": notify.email_enabled(),
            "webhook": bool(notify.webhook_url()),
        },
    }


class RegisterRequest(BaseModel):
    email: str
    password: str
    name: Optional[str] = None
    org_name: str


class LoginRequest(BaseModel):
    email: str
    password: str


class ApiKeyRequest(BaseModel):
    name: str = "API key"


class PartnerEvidenceRequest(BaseModel):
    geojson: dict
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    datasets: Optional[list[str]] = None
    product: str = "rainfall"


class InviteRequest(BaseModel):
    email: str
    role: str = "analyst"


class AcceptInviteRequest(BaseModel):
    token: str
    password: str
    name: Optional[str] = None


class WorkspaceProjectCreate(BaseModel):
    name: str
    portfolio: Optional[str] = None
    geojson: dict
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    datasets: Optional[list[str]] = None


class WorkspaceProjectPatch(BaseModel):
    name: Optional[str] = None
    portfolio: Optional[str] = None
    status: Optional[str] = None
    comment: Optional[str] = None
    watch: Optional[dict] = None
    datasets: Optional[list[str]] = None
    review_status: Optional[str] = None
    exception_reason: Optional[str] = None


class WorkspacePortfolioCreate(BaseModel):
    portfolio: str
    geojson: dict
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    datasets: Optional[list[str]] = None


class AttachReadingRequest(BaseModel):
    summary: dict
    cache_key: Optional[str] = None


def _bearer(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    return token if scheme.lower() == "bearer" and token else None


def _workspace_user(authorization: Optional[str]) -> dict:
    import workspace

    user = workspace.auth_user(_bearer(authorization) or "")
    if not user:
        raise HTTPException(status_code=401, detail="Sign in to use the workspace.")
    return user


def _project_for_read(project_id: str, authorization: Optional[str] = None):
    """One project, by its opaque id, scoped to the caller's organisation.

    A project created before organisation scoping carries no ``org_id``. Those
    are the published demo/shared dashboards: the 16-hex id is the capability,
    there is no list endpoint, and reads are allowed so an existing share link
    keeps working. Projects created by a workspace are readable only by that
    organisation -- a caller from another tenant gets 404, not 403, so the id
    cannot be used to probe for existence.
    """
    import workspace

    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.org_id:
        user = workspace.auth_user(_bearer(authorization) or "")
        if not user or user.get("org", {}).get("id") != project.org_id:
            raise HTTPException(status_code=404, detail="Project not found")
    return project


def _project_for_write(project_id: str, authorization: Optional[str] = None,
                       admin_key: Optional[str] = None):
    """One project the caller may change, or a refusal.

    Workspace-owned projects require a session in the owning organisation with a
    write role. A legacy/demo project has no owner to check against, so it is
    writable only with the server's admin key -- an unauthenticated caller can
    no longer overwrite or ingest from a public dashboard.
    """
    import workspace

    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.org_id:
        user = _workspace_user(authorization)
        if user.get("org", {}).get("id") != project.org_id:
            raise HTTPException(status_code=404, detail="Project not found")
        if user.get("role") not in {"owner", "admin", "analyst"}:
            raise HTTPException(status_code=403, detail="Your role is read-only.")
        return project, user
    require_admin_key(admin_key)
    return project, None


@app.post("/v1/auth/register")
async def register_account(payload: RegisterRequest, http_request: Request = None,
                           response: Response = None):
    import workspace

    _rate_limit("register", _client_host(http_request), 5, 300)
    try:
        result = workspace.register(payload.email, payload.password, payload.name, payload.org_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _set_session_cookie(response, result["token"])
    return result


@app.post("/v1/auth/login")
async def login_account(payload: LoginRequest, http_request: Request = None,
                        response: Response = None):
    import workspace

    _rate_limit("login", _client_host(http_request), 20, 60)
    try:
        result = workspace.login(payload.email, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    _set_session_cookie(response, result["token"])
    return result


@app.post("/v1/auth/logout")
async def logout_account(authorization: Optional[str] = Header(None),
                         response: Response = None):
    import workspace

    token = _bearer(authorization) or ""
    workspace.logout(token)
    response.delete_cookie(SESSION_COOKIE, path="/", secure=_cookie_secure(),
                           httponly=True, samesite="strict")
    return {"status": "ok"}


@app.post("/v1/auth/accept-invite")
async def accept_invite(payload: AcceptInviteRequest, http_request: Request = None,
                        response: Response = None):
    import workspace

    _rate_limit("invite_accept", _client_host(http_request), 10, 60)
    try:
        result = workspace.accept_invite(payload.token, payload.password, payload.name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _set_session_cookie(response, result["token"])
    return result


@app.get("/v1/workspace/api-keys")
async def workspace_api_keys(authorization: Optional[str] = Header(None)):
    import workspace

    user = _workspace_user(authorization)
    return {"status": "ok", "keys": workspace.list_api_keys(user)}


@app.post("/v1/workspace/api-keys")
async def workspace_create_api_key(payload: ApiKeyRequest,
                                   authorization: Optional[str] = Header(None)):
    import workspace

    user = _workspace_user(authorization)
    try:
        return {"status": "ok", "key": workspace.create_api_key(user, payload.name)}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.delete("/v1/workspace/api-keys/{key_id}")
async def workspace_delete_api_key(key_id: str,
                                   authorization: Optional[str] = Header(None)):
    import workspace

    user = _workspace_user(authorization)
    try:
        removed = workspace.delete_api_key(user, key_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not removed:
        raise HTTPException(status_code=404, detail="API key not found.")
    return {"status": "ok"}


@app.post("/v1/partner/evidence", status_code=202)
async def partner_evidence(payload: PartnerEvidenceRequest,
                           authorization: Optional[str] = Header(None)):
    import partners

    user = _workspace_user(authorization)
    job = partners.create(user["org"]["id"], payload.model_dump())
    asyncio.create_task(partners.run(job["id"]))
    return {"status": "accepted", "id": job["id"], "state": "queued"}


@app.get("/v1/partner/evidence/{job_id}")
async def partner_evidence_job(job_id: str,
                               authorization: Optional[str] = Header(None)):
    import partners

    user = _workspace_user(authorization)
    job = partners.get(user["org"]["id"], job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Evidence job not found.")
    return {"status": "ok", "job": job}


_EVIDENCE_KEYS = ("dem", "landcover", "landcover_history", "ndvi", "rainfall",
                  "chirps", "vegetation_series")


def _evidence_manifest(boundary, summary, *, datasets=None, window=None, extra=None):
    """The one manifest shape, server-side. The client mirror is
    client/lib/manifest.ts; both hash canonical JSON (sorted keys, compact
    separators) so a manifest from either surface verifies against the
    same summary. Sources cover every dataset present in the summary --
    the previous hardcoded five-key list silently dropped chirps and
    vegetation-series evidence from the provenance record."""
    summary = summary if isinstance(summary, dict) else {}
    sources = {}
    for key in _EVIDENCE_KEYS:
        payload = summary.get(key)
        if not isinstance(payload, dict) or not payload:
            continue
        evidence = payload.get("evidence") if isinstance(payload.get("evidence"), dict) else {}
        sources[key] = {
            "status": payload.get("status"),
            "source": payload.get("source") or payload.get("source_collection") or evidence.get("source"),
            "doi": payload.get("doi") or evidence.get("doi"),
            "license": payload.get("license") or evidence.get("license"),
            "resolution_m": payload.get("resolution_m"),
            "resolution_km": payload.get("resolution_km"),
            "window": payload.get("window") or payload.get("requested_window"),
            "warning": payload.get("warning"),
            "caveat": payload.get("caveat"),
        }

    def _hash(value) -> str:
        canonical = json.dumps(value or {}, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    manifest = {
        "schema": "geocontext.evidence-manifest.v1",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "application_version": APP_VERSION,
        "datasets": list(datasets) if datasets else sorted(sources),
        "window": window or {},
        "boundary_sha256": _hash(boundary),
        "summary_sha256": _hash(summary),
        "sources": sources,
        "confidence": summary.get("confidence"),
    }
    if extra:
        manifest.update(extra)
    return manifest


@app.post("/v1/billing/checkout")
def billing_checkout(payload: dict, authorization: Optional[str] = Header(None)):
    import billing

    user = _workspace_user(authorization)
    if user.get("role") not in {"owner", "admin"}:
        raise HTTPException(status_code=403, detail="Only an organisation owner or admin can start billing.")
    plan = str(payload.get("plan") or "").lower()
    if plan not in ("starter", "professional"):
        raise HTTPException(status_code=422, detail="Choose the Starter or Professional plan.")
    base = (os.getenv("PUBLIC_APP_URL") or "https://geocontextualize.tech").rstrip("/")
    try:
        checkout = billing.create_checkout(
            plan=plan, org_id=user["org"]["id"], email=user["email"],
            success_url=f"{base}/workspace?billing=active")
    except billing.BillingNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except billing.BillingError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"status": "ok", "checkout_url": checkout["checkout_url"]}


@app.post("/v1/billing/webhook")
async def billing_webhook(request: Request):
    import billing

    raw = await request.body()
    if not billing.verify_webhook_signature(raw, request.headers.get("creem-signature")):
        raise HTTPException(status_code=401, detail="Invalid webhook signature")
    try:
        payload = json.loads(raw.decode())
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Invalid webhook payload") from exc
    return {"status": "ok", **billing.apply_event(payload)}


@app.get("/v1/partner/evidence/{job_id}/manifest")
async def partner_evidence_manifest(job_id: str,
                                    authorization: Optional[str] = Header(None)):
    import hashlib
    import json

    import partners

    user = _workspace_user(authorization)
    job = partners.get(user["org"]["id"], job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Evidence job not found.")
    if job.get("status") != "ready":
        raise HTTPException(status_code=409, detail="Evidence is not ready yet.")
    boundary = (job.get("request") or {}).get("geojson") or {}
    summary = job.get("summary") or {}
    manifest = _evidence_manifest(
        boundary, summary,
        datasets=(job.get("request") or {}).get("datasets"),
        window={"start": (job.get("request") or {}).get("window_start"),
                "end": (job.get("request") or {}).get("window_end")},
        extra={"evidence_id": job["id"], "created_at": job.get("created_at"), "summary": summary},
    )
    return {"status": "ok", "manifest": manifest}


@app.get("/v1/workspace/members")
async def workspace_members(authorization: Optional[str] = Header(None)):
    import workspace

    user = _workspace_user(authorization)
    return {"status": "ok", "members": workspace.members(user)}


@app.post("/v1/workspace/invites")
async def workspace_invite(payload: InviteRequest,
                           authorization: Optional[str] = Header(None)):
    import workspace

    user = _workspace_user(authorization)
    try:
        return {"status": "ok", "invite": workspace.invite(user, payload.email, payload.role)}
    except (ValueError, PermissionError) as exc:
        raise HTTPException(status_code=403 if isinstance(exc, PermissionError) else 422,
                            detail=str(exc)) from exc


@app.get("/v1/auth/me")
async def account_me(authorization: Optional[str] = Header(None)):
    import workspace

    return {"status": "ok", "user": _workspace_user(authorization)}


@app.get("/v1/workspace/projects")
async def workspace_projects(authorization: Optional[str] = Header(None)):
    import workspace

    user = _workspace_user(authorization)
    return {"status": "ok", "projects": workspace.list_projects(user)}


@app.post("/v1/workspace/projects")
async def workspace_create_project(payload: WorkspaceProjectCreate,
                                  authorization: Optional[str] = Header(None)):
    import workspace

    user = _workspace_user(authorization)
    try:
        row = workspace.create_project(user, payload.model_dump())
    except (ValueError, PermissionError) as exc:
        raise HTTPException(status_code=403 if isinstance(exc, PermissionError) else 422,
                            detail=str(exc)) from exc
    return {"status": "ok", "project": row}


@app.post("/v1/workspace/portfolios/import")
async def workspace_import_portfolio(payload: WorkspacePortfolioCreate,
                                     authorization: Optional[str] = Header(None)):
    import workspace

    user = _workspace_user(authorization)
    geojson = payload.geojson or {}
    if geojson.get("type") != "FeatureCollection":
        raise HTTPException(status_code=422, detail="Upload a GeoJSON FeatureCollection.")
    try:
        result = workspace.create_portfolio(user, {
            "features": geojson.get("features") or [],
            "portfolio": payload.portfolio,
            "window_start": payload.window_start,
            "window_end": payload.window_end,
            "datasets": payload.datasets,
        })
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"status": "ok", **result}


@app.get("/v1/workspace/projects/{project_id}")
async def workspace_project(project_id: str, authorization: Optional[str] = Header(None)):
    import workspace

    user = _workspace_user(authorization)
    row = workspace.project(user, project_id)
    if not row:
        raise HTTPException(status_code=404, detail="Project not found.")
    return {"status": "ok", "project": row}


@app.patch("/v1/workspace/projects/{project_id}")
async def workspace_patch_project(project_id: str, payload: WorkspaceProjectPatch,
                                  authorization: Optional[str] = Header(None)):
    import workspace

    user = _workspace_user(authorization)
    try:
        row = workspace.update_project(user, project_id, payload.model_dump(exclude_unset=True))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {"status": "ok", "project": row}


@app.delete("/v1/workspace/projects/{project_id}")
async def workspace_delete_project(project_id: str,
                                   authorization: Optional[str] = Header(None)):
    import workspace

    user = _workspace_user(authorization)
    try:
        removed = workspace.delete_project(user, project_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not removed:
        raise HTTPException(status_code=404, detail="Project not found.")
    return {"status": "ok"}


@app.post("/v1/workspace/projects/{project_id}/open-dashboard")
def workspace_open_dashboard(project_id: str, authorization: Optional[str] = Header(None)):
    """Open (creating on first use) the legacy dashboard record for a
    workspace project. The dashboard and field-data panel still run on the
    legacy store; this bridge mints its record from the workspace row and
    links the ids, so one site has one front door instead of two stores the
    user must reconcile by hand."""
    import workspace
    from contract import ProjectCreate

    user = _workspace_user(authorization)
    row = workspace.project(user, project_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if not row.get("project_id"):
        legacy = projects.create(
            ProjectCreate(
                name=row["name"],
                geojson=row.get("geojson") or {},
                window_start=row.get("window_start"),
                window_end=row.get("window_end"),
                datasets=row.get("datasets") or [],
            ),
            org_id=user["org"]["id"],
        )
        projects.save_records(legacy.id, [], snapshot=row.get("last_summary") or {})
        workspace.set_project_legacy_id(user, project_id, legacy.id)
        return {"status": "ok", "dashboard_url": f"/d/{legacy.id}", "project_id": legacy.id}
    return {"status": "ok", "dashboard_url": f"/d/{row['project_id']}", "project_id": row["project_id"]}


@app.get("/v1/workspace/projects/{project_id}/manifest")
async def workspace_project_manifest(project_id: str,
                                     authorization: Optional[str] = Header(None)):
    import hashlib
    import json

    import workspace

    user = _workspace_user(authorization)
    row = workspace.project(user, project_id)
    if not row:
        raise HTTPException(status_code=404, detail="Project not found.")
    summary = row.get("last_summary") or {}
    boundary = row.get("geojson") or {}
    manifest = _evidence_manifest(
        boundary, summary,
        datasets=row.get("datasets") or [],
        window={"start": row.get("window_start"), "end": row.get("window_end")},
        extra={
            "project_id": row["id"],
            "name": row["name"],
            "portfolio": row.get("portfolio"),
            "version": row.get("version"),
            "last_checked_at": row.get("last_checked_at"),
            "cache_key": row.get("cache_key"),
            "quality": row.get("quality"),
        },
    )
    return {"status": "ok", "manifest": manifest}


@app.post("/v1/workspace/projects/{project_id}/refresh")
async def workspace_refresh_project(project_id: str,
                                    authorization: Optional[str] = Header(None)):
    import refresh
    import workspace

    user = _workspace_user(authorization)
    row = workspace.project(user, project_id)
    if not row:
        raise HTTPException(status_code=404, detail="Project not found.")
    if user.get("role") not in {"owner", "admin", "analyst"}:
        raise HTTPException(status_code=403, detail="Your role is read-only.")
    workspace.set_refresh_state(project_id, "queued")
    asyncio.create_task(refresh.refresh_project(project_id))
    return {"status": "ok", "state": "queued"}


@app.post("/v1/workspace/projects/{project_id}/attach")
async def workspace_attach_reading(project_id: str, payload: AttachReadingRequest,
                                   authorization: Optional[str] = Header(None)):
    import workspace

    user = _workspace_user(authorization)
    row = workspace.project(user, project_id)
    if not row:
        raise HTTPException(status_code=404, detail="Project not found.")
    # Checked before anything is written. The attach path used to create the
    # public project record and copy the tenant boundary into it, then call
    # workspace.attach_reading, whose role check refused a viewer -- leaving a
    # copy of the geometry in the public store despite the 403.
    if user.get("role") not in {"owner", "admin", "analyst"}:
        raise HTTPException(status_code=403, detail="Your role is read-only.")
    if payload.cache_key and not re.fullmatch(r"[0-9a-f]{32}", payload.cache_key):
        raise HTTPException(status_code=422,
                            detail="cache_key must be 32 hexadecimal characters")
    from contract import ProjectCreate

    project_ref = row.get("project_id")
    if project_ref and projects.get(project_ref):
        projects.save_records(project_ref, [], payload.summary)
    else:
        created = projects.create(ProjectCreate(
            name=f"{row['name']} · {row.get('portfolio') or 'Portfolio'}",
            type="custom",
            geojson=row["geojson"],
            bbox_area_km2=(payload.summary.get("analysis") or {}).get("bbox_area_km2"),
            window_start=row.get("window_start"),
            window_end=row.get("window_end"),
            datasets=row.get("datasets") or [],
            connectors=[],
        ))
        projects.save_records(created.id, [], payload.summary)
        project_ref = created.id
    try:
        row = workspace.attach_reading(user, project_id, project_ref, payload.cache_key)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {"status": "ok", "project": row, "dashboard": f"/d/{project_ref}"}


class LeadRequest(BaseModel):
    email: str
    company: Optional[str] = None
    role: Optional[str] = None
    use_case: Optional[str] = None
    source: str = "playbook"


@app.post("/v1/aoi/quality")
async def aoi_quality(payload: dict):
    import quality

    geometry = payload.get("geometry") or payload
    return {"status": "ok", "quality": quality.aoi_quality(geometry)}


@app.post("/v1/leads")
async def capture_lead(payload: LeadRequest, http_request: Request = None):
    import leads

    _rate_limit("leads", _client_host(http_request), 10, 60)
    try:
        lead = leads.add(payload.email, payload.company, payload.role,
                         payload.use_case, payload.source)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "status": "ok",
        "download_url": "/lead-magnet/portfolio-land-evidence-playbook.pdf",
        "lead_id": lead["id"],
    }


@app.get("/v1/benchmarks")
async def benchmark_for_point(lat: float, lon: float, year: Optional[int] = None,
                              http_request: Request = None):
    """Containing administrative unit and its land-cover composition.

    A benchmark answers "is this area unusual for where it is?" rather than
    "how has it changed?". It is deliberately one coarse COG read at the
    containing unit's resolution, not a full re-run of the reading.
    """
    import areas
    from indicators import resolution_for

    _validate_year(year)
    _rate_limit("benchmark", _client_host(http_request), 30, 60)
    try:
        resolver = areas.GaulResolver()
        area = areas.resolve_area(resolver, lat=lat, lon=lon, simplify=0.002)
    except areas.ResolverUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except areas.ResolverError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    bbox = list(area.bbox)
    resolution = resolution_for(area.area_km2, "landcover")[0]
    assets = await _find_core_assets(
        bbox, need_dem=False, need_landcover=True, landcover_year=year,
    )
    used_year = assets.get("_landcover_year", year)
    landcover = compute_landcover_percentages(
        assets.get("landcover") or [],
        area.geometry,
        year=used_year,
        resolution_m=max(250, int(resolution)),
    )
    if landcover.get("error"):
        return {"status": "unavailable", "reason": landcover["error"], "area": {
            "name": area.name, "level": area.level, "country": area.country,
            "area_km2": round(area.area_km2, 2), "source": area.source,
        }}
    return {
        "status": "ok",
        "area": {
            "name": area.name,
            "level": area.level,
            "country": area.country,
            "area_km2": round(area.area_km2, 2),
            "source": area.source,
            "notes": list(area.notes),
        },
        "year": used_year,
        "landcover": landcover,
    }


@app.get("/v1/projects/{project_id}", response_model=Project)
def get_project(project_id: str, authorization: Optional[str] = Header(None)) -> dict:
    """One saved project by its opaque id.

    The id is a capability: shared demo dashboards are read without a session.
    A project created by a workspace is readable only by that organisation.
    Connector configuration is redacted because it is where the browser used to
    keep ArcGIS/KoBo/EarthRanger tokens.
    """
    project = _project_for_read(project_id, authorization)
    return projects.view(project)


@app.post("/v1/projects/{project_id}/records", response_model=Project)
def save_project_records(project_id: str, payload: ProjectRecords,
                         authorization: Optional[str] = Header(None),
                         x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key")) -> dict:
    """Save the enriched observations and the AOI snapshot with the project."""
    project, _user = _project_for_write(project_id, authorization, x_admin_key)
    updated = projects.save_records(project.id, payload.records, payload.snapshot)
    if updated is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return projects.view(updated)


@app.delete("/v1/projects/{project_id}")
def delete_project(project_id: str,
                   authorization: Optional[str] = Header(None),
                   x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key")) -> dict[str, str]:
    project, user = _project_for_write(project_id, authorization, x_admin_key)
    if user is not None and user.get("role") not in {"owner", "admin"}:
        raise HTTPException(status_code=403, detail="Only an owner or admin can delete a project.")
    if not projects.delete(project.id):
        raise HTTPException(status_code=404, detail="Project not found")
    return {"deleted": project.id}


@app.post("/v1/projects/{project_id}/ingest", response_model=IngestResponse)
def ingest_project(project_id: str,
                   override: Optional[Connector] = None,
                   authorization: Optional[str] = Header(None),
                   x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
                   http_request: Request = None) -> IngestResponse:
    """Run the project's connector and return normalised observations.

    The observations are then enriched by the same pipeline as an upload; the
    connector only knows how to fetch, not how to analyse.

    A stored connector no longer carries its credential -- see ``projects.create``
    -- so the caller supplies the connector again here. The body is optional so a
    connector that needs no credential still works from its stored form.
    """
    project, _user = _project_for_write(project_id, authorization, x_admin_key)
    _rate_limit("project_ingest", _client_host(http_request), 12, 60)
    if not project.connectors:
        raise HTTPException(status_code=400, detail="The project has no connector.")
    stored = project.connectors[0]
    connector = override or stored
    if override is not None and (override.kind or "").strip().lower() != stored.kind:
        raise HTTPException(status_code=422, detail="The connector kind does not match the project.")
    try:
        bbox = _feature_bbox(_as_feature(project.geojson))
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not read the project AOI: {exc}",
        ) from exc
    if connector.kind == "arcgis":
        observations, errors = connectors.fetch_arcgis({**connector.config, "bbox": bbox})
    elif connector.kind == "kobo":
        observations, errors = connectors.fetch_kobo({
            **connector.config,
            "bbox": bbox,
            "start": project.window_start,
            "end": project.window_end,
        })
    elif connector.kind == "earthranger":
        observations, errors = connectors.fetch_earthranger({
            **connector.config,
            "bbox": bbox,
            "start": project.window_start,
            "end": project.window_end,
        })
    else:
        raise HTTPException(
            status_code=400,
            detail=f"The {connector.kind} connector is not implemented yet.",
        )
    return IngestResponse(
        project_id=project.id,
        connector=connector.name,
        observations=observations,
        errors=errors,
    )

def require_admin_key(
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
) -> None:
    """Gate the destructive endpoints.

    Deleting a cached series is cheap to do and impossible to undo from outside, so
    an open endpoint is a way for anyone who can reach the API to blank the
    portfolio. The pattern is a shared secret in a header, refused outright when
    unset rather than defaulted to open.
    """
    configured = (os.getenv("ADMIN_API_KEY") or "").strip()
    if not configured:
        raise HTTPException(
            status_code=503,
            detail="this endpoint is disabled: set ADMIN_API_KEY on the server",
        )
    if not x_admin_key or not secrets.compare_digest(x_admin_key.strip(), configured):
        raise HTTPException(status_code=401, detail="missing or invalid X-Admin-Key header")


class ForgetRequest(BaseModel):
    """Identify a study area to remove, by geometry or by cache key."""
    geojson: Optional[Dict[str, Any]] = None
    cache_key: Optional[str] = None


@app.get("/areas/countries")
async def areas_countries():
    """The countries the boundary service can name, for the boundary browser.

    Resolving by name needs the reader to already know the spelling; browsing
    does not. This is the first rung of the country -> region -> district picker,
    so a reader can drill down to a unit instead of typing one.
    """
    import areas

    resolver = areas.GaulResolver()
    try:
        payload = await asyncio.to_thread(resolver.get, "countries", {})
    except Exception as exc:  # noqa: BLE001 - degrade to the search path
        raise HTTPException(status_code=503, detail=f"could not list countries: {exc}") from exc
    entries = payload.get("countries") if isinstance(payload, dict) else payload
    names = sorted(str(entry.get("name")) for entry in entries if isinstance(entry, dict) and entry.get("name"))
    return {"countries": names}


@app.get("/areas/browse")
async def areas_browse(country: str, level: int = 1, query: Optional[str] = None):
    """The units of one country at one level, as a list rather than a search.

    Returns names, ids and parents -- no geometry. A picker needs to show what
    can be chosen; a district outline is a few hundred points and sending those
    for a list would make the list slow to render and no easier to read from.
    The outline is fetched once, when the reader commits to a unit.

    ADM2 carries the ADM1 it sits under, so a reader can narrow to a district by
    region without a separate request.
    """
    import areas

    resolver = areas.GaulResolver()
    try:
        items = await asyncio.to_thread(
            resolver.get, "boundary-index", {"country": country, "level": level})
    except areas.ResolverUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except areas.ResolverError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rows = [
        {
            "id": item.get("id"),
            "name": item.get("name"),
            "parent_name": item.get("parent_name"),
        }
        for item in (items.get("items") or [])
        if item.get("name")
    ]
    if query:
        needle = query.strip().lower()
        rows = [row for row in rows if needle in str(row["name"]).lower()]
    return {"country": country, "level": level, "units": rows}


@app.get("/areas/outline")
async def areas_outline(id: str, level: int = 1, simplify: float = 0.02):
    """One unit's outline, ready to become the study area.

    Committing to a unit is the moment geometry is wanted, and the last moment a
    request is made -- so it is a separate route from the list rather than folded
    into it.
    """
    import areas

    resolver = areas.GaulResolver()
    try:
        feature = await asyncio.to_thread(resolver.by_id, id, level, simplify)
    except areas.ResolverUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except areas.ResolverError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return feature


def _rainfall_by_key(key: str, indicator: str, *,
                     window_start: Optional[str] = None,
                     window_end: Optional[str] = None) -> dict:
    """Read a precomputed artefact by cache key, for either transport.

    Attaches evidence here, at the single place both verbs read through.
    ``contract.py`` has declared an evidence block required on every module for
    some time, and it was only ever emitted by ``/generate-context`` -- so a
    rainfall series fetched by key, or a series served from a worker artefact,
    arrived with no statement of what kind of number it was.
    """
    import jobs
    import rainfall

    if not re.fullmatch(r"[0-9a-f]{32}", key or ""):
        raise HTTPException(
            status_code=422,
            detail="cache_key must be 32 lowercase hex characters",
        )
    name = (indicator or "rainfall").strip().lower()
    if name in ("chirps", "rainfall"):
        # Two products for one measure, so the key alone is not the identity.
        return _with_rainfall_evidence(
            rainfall.cached_context_by_key(key, name,
                                            window_start=window_start,
                                            window_end=window_end), name)

    if name in jobs.RUNTIME_INDICATORS:
        artefact = jobs.read_artefact(key, name)
        # An artefact that does not span the requested window must not answer
        # for it: a 1-year vegetation series served for a 5-year window shows
        # the old window under the new label. Report it as not computed so
        # the caller queues the wider read.
        if artefact is not None and not jobs.artefact_covers(
                artefact, name, window_start, window_end):
            return {
                "status": "not_computed",
                "reason": "stored window does not cover the requested window",
                "message": f"No {name} has been computed for this area and window yet.",
                "cache_key": key,
            }
        return artefact or {
            "status": "not_computed",
            "reason": "no_computed_artefact",
            "message": f"No {name} has been computed for this area yet.",
            "cache_key": key,
        }
    raise HTTPException(
        status_code=422,
        detail=f"{indicator!r} is not a rainfall product or a runtime indicator")


@app.get("/rainfall")
async def rainfall_lookup_by_key(cache_key: str, indicator: str = "rainfall",
                                 window_start: Optional[str] = None,
                                 window_end: Optional[str] = None):
    """Read a computed series by key, without resending the polygon.

    The client has always called this with GET and a query string, while the
    route was registered POST-only, so every vegetation-series fetch returned
    405 and the chart behind it could never render. A key-addressed read is a
    GET by any reading of the verb, so the transport follows the intent rather
    than the other way around.
    """
    result = await asyncio.to_thread(
        _rainfall_by_key, cache_key.strip(), indicator,
        window_start=window_start, window_end=window_end)
    import rainfall

    return {
        "rainfall": _public_module(result),
        "cache_key": cache_key.strip(),
        "analysis": {
            "bbox_area_km2": None,
            "mode": "cache lookup",
            "remote_configured": rainfall.remote_prefix() is not None,
        },
    }


@app.post("/rainfall")
async def rainfall_lookup(request: RainfallLookupRequest,
                          window_start: Optional[str] = None,
                          window_end: Optional[str] = None):
    """Return the precomputed rainfall series for a study area.

    Separate from ``/generate-context`` on purpose. There the admission policy is
    about bounding raster work, but rainfall is a cache lookup: reading a series
    costs a millisecond and about 1 KB. Applying the raster caps here made the
    published portfolio unreachable for the very areas it was built for.
    """
    import rainfall

    if request.cache_key:
        # A caller that already knows the key never resends a polygon, which for a
        # detailed conservancy is a megabyte of coordinates.
        key = request.cache_key.strip()
        result = await asyncio.to_thread(
            _rainfall_by_key, key, request.indicator or "rainfall",
            window_start=window_start, window_end=window_end)
        bbox_area = None
    else:
        if not request.geojson:
            raise HTTPException(status_code=422, detail="supply geojson or cache_key")
        area = await asyncio.to_thread(validate_for_lookup, request.geojson)
        key = rainfall.geometry_hash(area["feature"]["geometry"])
        cached = await asyncio.to_thread(
            rainfall.cached_context, area["feature"]["geometry"],
            window_start=window_start, window_end=window_end)
        result = _with_rainfall_evidence(cached)
        bbox_area = round(area["bbox_area_km2"], 2)
    return {
        "rainfall": _public_module(result),
        "cache_key": key,
        "analysis": {
            "bbox_area_km2": bbox_area,
            "mode": "cache lookup",
            "remote_configured": rainfall.remote_prefix() is not None,
        },
    }


@app.post("/rainfall/plan")
async def plan_rainfall(
    payload: SubmitRequest,
    window_start: str = "",
    window_end: str = "",
):
    """What would be computed for this area, without queueing anything.

    Read-only, so the caller can show what it will cost in resolution and time
    before committing. The synchronous endpoint refuses a large area outright, so
    this is the honest way to tell a user what they would actually get instead.
    """
    import indicators
    import jobs

    if not payload.geojson:
        raise HTTPException(status_code=422, detail="supply geojson to plan an area")
    area = await asyncio.to_thread(validate_for_lookup, payload.geojson)
    # Deduplicated: the pricing loop below is one plan per entry, and the same
    # name repeated 2,000 times used to buy 2,000 identical plans and upstream
    # checks for one area.
    requested = list(dict.fromkeys(
        d.strip().lower()
        for d in (payload.indicator or "").split(",")
        if d.strip().lower() in jobs.INDICATORS
    )) or ["rainfall"]
    plans = []
    for indicator in requested:
        plan = indicators.plan_indicator(
            indicator, area["bbox_area_km2"],
            start=window_start or None, end=window_end or None,
            # Named here too: a preview that prices a CHIRPS job with ERA5's
            # cost tells the reader to wait 24 seconds for three minutes of work,
            # and the preview is what they decide on.
            product=(payload.product or "rainfall").strip().lower(),
        )
        plan["already_computed"] = jobs._product_ready(
            rainfall_hash(area["feature"]["geometry"]),
            (payload.product or "rainfall").strip().lower(),
            start=window_start or None, end=window_end or None,
        )
        plans.append(plan)
    return {
        "plans": plans,
        "analysis": {
            "bbox_area_km2": round(area["bbox_area_km2"], 2),
            "synchronous_limit_km2": MAX_SYNC_BBOX_KM2,
            "cache_key": rainfall_hash(area["feature"]["geometry"]),
        },
    }


@app.post("/rainfall/submit")
async def submit_rainfall(
    payload: SubmitRequest,
    http_request: Request = None,
    window_start: str = "",
    window_end: str = "",
):
    """Queue a study area for precomputation, and return immediately.

    Computing a series takes about 60 seconds of ERA5 reads, so this never waits
    for it. The job record is durable: it survives a restart, and the runner
    completes whatever is still pending. An area that already has a series is
    reported ready without queueing.
    """
    import jobs

    _rate_limit("rainfall_submit", _client_host(http_request), 6, 60)
    if not payload.geojson:
        raise HTTPException(status_code=422, detail="supply geojson to submit an area")
    area = await asyncio.to_thread(validate_for_lookup, payload.geojson)
    key = rainfall_hash(area["feature"]["geometry"])
    indicator = (payload.indicator or "rainfall").strip().lower()
    if indicator not in jobs.INDICATORS:
        raise HTTPException(
            status_code=422,
            detail=f"unknown indicator {indicator!r}; choose from {list(jobs.INDICATORS)}",
        )

    product = (payload.product or "rainfall").strip().lower()
    if indicator == "rainfall":
        import rainfall

        try:
            rainfall.reader_for(product)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    # The window must reach the job. It used to reach only the pricing estimate
    # (plan_indicator below), so every offline job computed the hard default
    # 2010-2026 regardless of what the reader asked for -- the window was ignored
    # for the compute even as it framed the price. Now both ends travel with the
    # job, for rainfall and for the raster indicators alike.
    existing = jobs.read_job(key, indicator)
    was_pending = bool(existing and existing.get("state") == jobs.PENDING)
    state = jobs.submit(
        area["feature"]["geometry"],
        indicator=indicator,
        start=(window_start or None) or "2010-01-01",
        end=(window_end or None),
        label=(area["feature"].get("properties") or {}).get("NAME"),
        submitted_by=_client_host(http_request),
        product=product if indicator == "rainfall" else None,
    )

    if state.get("state") == jobs.PENDING and not was_pending and RAINFALL_AUTORUN:
        _autorun_jobs()
    # Say up front what the worker will do with the area, because a large area is
    # answered at a coarser resolution rather than refused, and the caller should
    # know which they are getting.
    import indicators

    # The product is named here too. A plan that prices a CHIRPS job with ERA5's
    # cost tells the reader to wait 24 seconds for three minutes of work, which is
    # the estimate the interface puts in front of them.
    planned = indicators.plan_indicator(
        indicator,
        area["bbox_area_km2"],
        start=window_start or None,
        end=window_end or None,
        product=(payload.product or "rainfall").strip().lower(),
    )
    return {
        "submission": state,
        "cache_key": key,
        "indicator": indicator,
        "product": product if indicator == "rainfall" else None,
        "planned": planned,
        "analysis": {
            "bbox_area_km2": round(area["bbox_area_km2"], 2),
            "compute_seconds_typical": (planned or {}).get("estimated_seconds"),
        },
    }


def _autorun_jobs() -> None:
    """Run one worker sweep in its own process, best effort, one at a time.

    A subprocess rather than a thread, for two reasons. The runner is async, and
    a coroutine handed to ``to_thread`` is never awaited; and the vegetation path
    takes a semaphore bound to the server's event loop, which cannot be used from
    another loop. Either way the same code path the container runs is the right
    one to run.

    The process is single-flight. A sweep drains every pending job, so a second
    concurrent sweep does no useful work and competes for the same worker lock.
    The old code discarded the ``spawn`` function rather than the task it
    created, so it never learned a sweep had finished and spawned one per
    request.

    The job record is what makes a submission durable, so losing this to a restart
    costs nothing but a delay: the supervised worker picks the job up.
    """
    import sys

    global _RAINFALL_SPAWN_ACTIVE
    with _RAINFALL_SPAWN_LOCK:
        if _RAINFALL_SPAWN_ACTIVE:
            return
        _RAINFALL_SPAWN_ACTIVE = True

    async def spawn():
        global _RAINFALL_SPAWN_ACTIVE
        try:
            await asyncio.create_subprocess_exec(
                sys.executable, "-m", "worker", "--once",
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
        except Exception:  # noqa: BLE001 - best effort by definition
            pass
        finally:
            with _RAINFALL_SPAWN_LOCK:
                _RAINFALL_SPAWN_ACTIVE = False

    try:
        task = asyncio.get_running_loop().create_task(spawn())
        _RAINFALL_TASKS.add(task)
        task.add_done_callback(_RAINFALL_TASKS.discard)
    except RuntimeError:
        with _RAINFALL_SPAWN_LOCK:
            _RAINFALL_SPAWN_ACTIVE = False


@app.get("/rainfall/status")
async def rainfall_status(cache_key: str, indicator: str = "rainfall",
                       product: str = "rainfall",
                       window_start: Optional[str] = None,
                       window_end: Optional[str] = None):
    """State of one area's submission, without resending its polygon.

    The window is part of "ready": a series computed for a narrower window must
    not report ready for the wider one. Without it the poller saw ready and the
    reader was shown the old window under the new window's label.
    """
    if not re.fullmatch(r"[0-9a-f]{32}", cache_key or ""):
        raise HTTPException(status_code=422, detail="cache_key must be 32 lowercase hex characters")
    import jobs

    return {
        # The indicator matters: the client polls once per queued module, and
        # asking for the rainfall job's state while a vegetation job is running
        # reported the wrong module -- "not_submitted" when no rainfall series
        # existed, and a false "ready" when one did.
        "submission": jobs.status_for(cache_key, indicator.strip().lower() or "rainfall",
                                     start=window_start, end=window_end),
        "product": product.strip().lower() or "rainfall",
        # Present for the product actually asked about. Asking about ERA5 while a
        # CHIRPS job runs reports "computed" off the wrong series.
        "computed": jobs._product_ready(cache_key, product.strip().lower() or "rainfall",
                                       start=window_start, end=window_end),
    }


def rainfall_cache_present(key: str) -> bool:
    import rainfall

    return rainfall.read_cache(key) is not None


def rainfall_hash(geometry: dict) -> str:
    import rainfall

    return rainfall.geometry_hash(geometry)


@app.post("/admin/rainfall/forget")
async def forget_rainfall_series(
    payload: ForgetRequest,
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
):
    """Delete a cached rainfall series for one study area.

    The cache is keyed by a hash of the submitted geometry and holds that area's
    monthly series, so it is a record about a specific piece of land even though
    the polygon itself is never stored. A request to remove an area's data cannot
    be honoured without this.

    Only exact 32-character keys are removed, and only files that look like
    series, so a malformed or hostile key reaches nothing else. The per-read cell
    cache is shared between areas and is deliberately left alone.

    Requires the ``X-Admin-Key`` header. Removing a series cannot be undone from
    outside, so an open endpoint is a way to blank the portfolio.
    """
    require_admin_key(x_admin_key)
    import rainfall

    if payload.geojson:
        geom = payload.geojson.get("geometry") if payload.geojson.get("type") == "Feature" else payload.geojson
        if not isinstance(geom, dict) or geom.get("type") not in {"Polygon", "MultiPolygon"}:
            raise HTTPException(status_code=422, detail="geojson must be a polygon or Feature")
        key = rainfall.geometry_hash(geom)
    else:
        key = (payload.cache_key or "").strip()
        if not key:
            raise HTTPException(status_code=422, detail="supply geojson or cache_key")

    if not re.fullmatch(r"[0-9a-f]{32}", key):
        raise HTTPException(status_code=422, detail="cache_key must be 32 hexadecimal characters")

    if rainfall.cache_path(key).parent.resolve() != rainfall.cache_dir().resolve():
        raise HTTPException(status_code=400, detail="refusing a path outside the cache")
    # Both stores: clearing only the local copy would leave the published artefact
    # in the bucket, which is the copy that survives a redeploy.
    outcome = rainfall.forget(key)
    import jobs

    job_dropped = jobs.drop(key)
    print(f"rainfall cache: local={outcome['local']} remote={outcome['remote']} "
          f"job_dropped={job_dropped} for {key}", file=sys.stderr)
    return {"cache_key": key, "removed": bool(outcome["local"] or outcome["remote"]),
            "local": outcome["local"], "remote": outcome["remote"],
            "job_record_dropped": job_dropped, "data": "rainfall series"}


@app.post("/rainfall/forget")
async def forget_my_area(payload: ForgetRequest, http_request: Request = None):
    """Let a user remove the record their own analysis created.

    We hold a series derived from the polygon someone submitted, plus a job
    record naming it, and there is no account system to ask them through. Without
    this, a user has no way to withdraw what they handed over -- which contradicts
    the privacy position the rest of the app argues for. The admin route cannot
    do it: it is keyed on a secret a browser does not have.

    **Why the key alone is enough.** The cache key is a hash of the submitted
    geometry, so holding it means you submitted that geometry. Guessing one is a
    128-bit preimage, which is not a thing anyone does by accident.

    **What this does not give you.** If two people analyse the *same* boundary
    they get the *same* key, so one can remove the other's series. That is a real
    limitation and it is the price of having no accounts. It is bounded rather
    than free, because what is removed is a derived climate series over a
    published reanalysis: not personal, not secret, and the worker will recompute
    it on the next request. The cost is a little compute, not data loss.

    Deliberately narrow: exact 32-hex keys only, artefacts for that key only, and
    the shared per-read cell cache is left alone because it is keyed by grid
    rather than by area and other areas still read from it.
    """
    import rainfall

    key = (payload.cache_key or "").strip()
    if not key:
        raise HTTPException(
            status_code=422,
            detail="supply the cache_key shown for this area",
        )
    if not re.fullmatch(r"[0-9a-f]{32}", key):
        raise HTTPException(
            status_code=422,
            detail="cache_key must be 32 hexadecimal characters",
        )
    if rainfall.cache_path(key).parent.resolve() != rainfall.cache_dir().resolve():
        raise HTTPException(status_code=400, detail="refusing a path outside the cache")

    outcome = rainfall.forget(key)
    import jobs

    # rainfall is not in RUNTIME_INDICATORS -- it has its own job record.
    dropped = {name: jobs.drop(key, name)
               for name in (*jobs.RUNTIME_INDICATORS, "rainfall")}
    print(
        f"rainfall forget: user request removed local={outcome['local']} "
        f"remote={outcome['remote']} jobs={dropped} for {key}",
        file=sys.stderr,
    )
    return {
        "cache_key": key,
        "removed": bool(outcome["local"] or outcome["remote"] or any(dropped.values())),
        "local": outcome["local"],
        "remote": outcome["remote"],
        "job_records_dropped": dropped,
        "data": "the rainfall series and any queued jobs for this area",
    }


@app.post("/questions/compare")
async def compare_areas(request: Request):
    """Rank several areas on the same measures. The planner's question.

    Areas may be given as geometry, or by anything the resolver understands --
    an administrative id, a country and level, a point, a box -- so "these
    twenty wards" does not require twenty files. Resolution is per area and the
    resolver's own failures are reported per area rather than failing the batch:
    one misspelled ward out of twenty should not lose the other nineteen.

    The cell count travels with every area, because for precipitation two areas
    inside one grid cell are the same measurement and a ranking between them is
    noise dressed as a finding.
    """
    import areas as areas_module
    import questions as questions_module

    body = await request.json()
    specs = body.get("areas") or []
    if not isinstance(specs, list) or not specs:
        raise HTTPException(status_code=422, detail="supply a non-empty list of areas")
    if len(specs) > MAX_COMPARE_AREAS:
        raise HTTPException(
            status_code=422,
            detail=f"at most {MAX_COMPARE_AREAS} areas may be compared at once",
        )

    try:
        window = questions_module.parse_window(start=body.get("start"),
                                               end=body.get("end"),
                                               years=body.get("years"))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    resolver = areas_module.GaulResolver()
    resolved, failures = [], []
    for index, spec in enumerate(specs):
        spec = spec if isinstance(spec, dict) else {"geojson": spec}
        try:
            if spec.get("geojson"):
                aoi = await asyncio.to_thread(validate_for_lookup, spec["geojson"])
                area = areas_module.Area(
                    geometry={"type": "Feature", "properties": {},
                              "geometry": aoi["feature"]["geometry"]},
                    bbox=tuple(aoi["bbox"]), area_km2=aoi["bbox_area_km2"],
                    name=spec.get("name"), source="supplied")
            else:
                area = areas_module.resolve_area(
                    resolver, id=spec.get("id"), level=spec.get("level"),
                    country=spec.get("country"), admin1=spec.get("admin1"),
                    admin2=spec.get("admin2"), lat=spec.get("lat"),
                    lon=spec.get("lon"), bbox=spec.get("bbox"))
        except areas_module.ResolverError as exc:
            failures.append({"index": index, "name": spec.get("name"),
                             "reason": exc.reason, "detail": str(exc)})
            continue
        except HTTPException as exc:
            failures.append({"index": index, "name": spec.get("name"),
                             "reason": "invalid_area", "detail": str(exc.detail)})
            continue
        resolved.append(area)

    if not resolved:
        raise HTTPException(status_code=404,
                            detail="none of those areas could be resolved")

    plan = questions_module.plan_comparison([a.describe() for a in resolved], window)
    return {
        "plan": plan,
        "areas": [a.describe() for a in resolved],
        "unresolved": failures,
    }


@app.get("/questions")
async def list_questions():
    """The four questions, and what each one costs to answer.

    Published so a client can offer the right control for the right persona
    without hard-coding the answer: `compare` needs several areas, `history` and
    `watch` need dates, and all four differ in whether they can be answered
    inside a request.
    """
    import questions

    return {
        "questions": list(questions.QUESTIONS),
        "needs": {k: list(v) for k, v in questions.QUESTION_NEEDS.items()},
        "presets_years": list(questions.DEFAULT_PRESETS_YEARS),
        "monthly_bin_limit": questions.MONTHLY_BIN_LIMIT,
        "note": "dates are the primary input; the label, bin width, comparison "
                "normal and routing are all derived from them",
    }


@app.get("/questions/plan")
async def plan_a_question(
    question: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    years: Optional[int] = None,
    product: Optional[str] = None,
):
    """What answering this would fetch, and whether it can happen inside a request.

    The plan without the work. It is what a client calls to decide between
    showing a result now and offering the offline route, and it costs no raster
    read -- so it stays fast enough to call before deciding what to show.
    """
    import questions

    try:
        window = questions.parse_window(start=start, end=end, years=years)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    try:
        plan = questions.plan_question(
            question, window, products=(product,) if product else None)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return plan.describe()


def _geojson_crs_name(geojson: dict) -> Optional[str]:
    crs = geojson.get("crs") if isinstance(geojson, dict) else None
    if not isinstance(crs, dict):
        return "EPSG:4326"
    props = crs.get("properties") if isinstance(crs.get("properties"), dict) else {}
    name = props.get("name") or crs.get("name")
    if name:
        return str(name)
    code = props.get("code") or props.get("codeSpace")
    if code is not None:
        return f"EPSG:{code}"
    return "EPSG:4326"


def _reproject_coords(node, transformer):
    if isinstance(node, (list, tuple)):
        if len(node) >= 2 and all(isinstance(x, (int, float)) for x in node[:2]):
            x, y = transformer.transform(node[0], node[1])
            return [x, y] + list(node[2:])
        return [_reproject_coords(item, transformer) for item in node]
    return node


_WGS84_NAMES = {"EPSG:4326", "OGC:CRS84", "URN:OGC:DEF:CRS:OGC:1.3:CRS84"}


def _reproject_geojson_to_wgs84(geojson: dict, src_crs: Optional[str] = None) -> dict:
    """Reproject a GeoJSON object to EPSG:4326 when a CRS is declared.

    A CRS member is inherited by the Features and FeatureCollections under it.
    The old version only looked at each object's own top level, so a
    FeatureCollection declaring EPSG:32736 in the root was read as degrees: a
    first vertex of [733645, 9828562] was accepted as a longitude/latitude pair.
    The transformer is resolved here and passed down, and an unknown CRS is a
    400 rather than a silently untransformed geometry.
    """
    if not isinstance(geojson, dict):
        return geojson
    declared = "crs" in geojson
    current = _geojson_crs_name(geojson) if declared else (src_crs or "EPSG:4326")
    if current.upper() not in _WGS84_NAMES:
        try:
            from pyproj import Transformer
            transformer = Transformer.from_crs(current, "EPSG:4326", always_xy=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Unsupported CRS {current!r}: {exc}")
    else:
        transformer = None

    out = dict(geojson)
    if transformer is not None and "coordinates" in out:
        out["coordinates"] = _reproject_coords(out["coordinates"], transformer)
    if "geometry" in out and isinstance(out["geometry"], dict):
        out["geometry"] = _reproject_geojson_to_wgs84(out["geometry"], current)
    if "features" in out and isinstance(out["features"], list):
        out["features"] = [_reproject_geojson_to_wgs84(f, current) for f in out["features"]]
    if "geometries" in out and isinstance(out["geometries"], list):
        out["geometries"] = [_reproject_geojson_to_wgs84(g, current) for g in out["geometries"]]
    out.pop("crs", None)
    return out


@app.post("/areas/canonicalize")
async def canonicalize_uploaded_area(request: GeoJSONRequest):
    """Canonicalize an uploaded GeoJSON into a WGS84 Feature."""
    reprojected = await asyncio.to_thread(_reproject_geojson_to_wgs84, request.geojson)
    return await asyncio.to_thread(
        canonicalize_geojson, reprojected,
        max_bytes=MAX_GEOJSON_BYTES, max_vertices=MAX_LOOKUP_VERTICES)


@app.get("/areas/resolve")
async def resolve_study_area(
    http_request: Request,
    id: Optional[str] = None,
    level: Optional[int] = None,
    country: Optional[str] = None,
    admin1: Optional[str] = None,
    admin2: Optional[str] = None,
    name: Optional[str] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    bbox: Optional[str] = None,
    simplify: Optional[float] = None,
):
    """Turn however the caller can name an area into one canonical geometry.

    Four ways in, because that is how people arrive: an administrative id from
    another system, a country and level from a report, a point from a phone, and
    a box from a spreadsheet. Until now only the fourth worked, and only if the
    caller had the file.

    Kept separate from the product registry on purpose. A product yields a
    Measure; this yields an Area. Putting an Area in the registry would blur the
    one thing that makes the registry usable -- that every entry describes
    something that produces a number.
    """
    import areas

    _rate_limit_resolve(_client_host(http_request))
    # No parameter at all used to reach resolve_by_name with an empty query and
    # fall through to an IndexError -- a 500 for a request that named nothing.
    if not (id or country or name or bbox or lat is not None or
            (admin1 and admin2)):
        raise HTTPException(
            status_code=422,
            detail="supply an id, a name, a country and level, a point, or a bbox",
        )

    def resolve_now():
        resolver = areas.GaulResolver()
        # A single free-text name is the common case from the interface, and it
        # is not the shape the boundary service takes -- so it goes through the
        # translator rather than being passed through and silently missing.
        if country is None and not (id or lat is not None or bbox
                                    or (admin1 and admin2)):
            try:
                return areas.resolve_by_name(resolver, name, simplify=simplify)
            except (areas.ResolverError, areas.ResolverUnavailable) as gaul_error:
                # GAUL remains the primary source. If its index/service cannot
                # resolve a typed name, try the live geoBoundaries catalog.
                parts = [part.strip() for part in (name or "").split(",") if part.strip()]
                try:
                    fallback = areas.GeoBoundariesResolver()
                    if len(parts) > 1:
                        try:
                            feature = fallback.by_name(parts[0], 2, admin2=parts[1])
                            level_note = "district (level 2)"
                        except areas.ResolverError:
                            feature = fallback.by_name(parts[0], 1, admin1=parts[1])
                            level_note = "region/county (level 1)"
                    else:
                        feature = fallback.by_name(parts[0], 0)
                        level_note = "country (level 0)"
                    return areas._area_from_feature(
                        feature, source="name", resolver=fallback.name,
                        notes=(f"Resolved from the live geoBoundaries open dataset as {level_note}; "
                               "boundary currency and source vary by country.",))
                except areas.ResolverUnavailable:
                    raise gaul_error
        return areas.resolve_area(
            resolver, id=id, level=level, country=country,
            admin1=admin1, admin2=admin2, lat=lat, lon=lon, bbox=bbox,
            simplify=simplify)

    try:
        # The resolver makes blocking urllib calls with 10-20 s timeouts. Run it
        # in a thread so one slow lookup cannot freeze /health and every other
        # request on the single event loop.
        area = await asyncio.to_thread(resolve_now)
    except areas.ResolverUnavailable as exc:
        # The service is down, which is not the caller's fault and is not a 500.
        raise HTTPException(status_code=503, detail=str(exc))
    except areas.ResolverError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return area.describe()


def _public_module(payload):
    """Strip server-side geometry and filesystem paths from a stored module.

    A cached module keeps the submitted polygon for tile clipping and the COG
    path for rendering. Neither belongs in a response: the polygon is the
    tenant's boundary, and the path is server state. The tile endpoint reads
    both from the artefact itself, so a client never needs either to draw.
    """
    if not isinstance(payload, dict):
        return payload
    cleaned = dict(payload)
    for key in ("geometry", "tile_path", "cog_path"):
        cleaned.pop(key, None)
    return cleaned


@app.get("/context")
async def context_for_key(cache_key: str, indicators: Optional[str] = None,
                          window_start: Optional[str] = None,
                          window_end: Optional[str] = None,
                          product: Optional[str] = None):
    """A completed area's reading, assembled from the artefacts the worker wrote.

    `/generate-context` computes, and refuses anything past the synchronous cap --
    correctly, because a live read of 14,000 km2 takes minutes. So a queued area
    had no way to be *shown* once its jobs finished: the page re-ran the
    computation, got the same refusal, and displayed an error over four completed
    results. Queueing a large area produced work and no output.

    This reads what the worker already stored and assembles the same summary
    shape, so the interface is identical whether an area was read live or queued.
    Nothing is computed here; a missing artefact is reported as missing rather
    than fetched.
    """
    import jobs

    if not re.fullmatch(r"[0-9a-f]{32}", (cache_key or "").strip()):
        raise HTTPException(status_code=422,
                            detail="cache_key must be 32 hexadecimal characters")
    key = cache_key.strip()
    # One artefact read per name, no duplicates and a hard count. A URL with
    # ~2,000 copies of one name used to read the same file 2,000 times and stall
    # the single event loop for minutes; nothing about the response changed with
    # the repeats.
    wanted = list(dict.fromkeys(
        p.strip() for p in (indicators or
        "dem,landcover,landcover_history,ndvi,rainfall").split(",")
        if p.strip()
    ))
    if len(wanted) > MAX_CONTEXT_INDICATORS:
        raise HTTPException(
            status_code=422,
            detail=f"at most {MAX_CONTEXT_INDICATORS} indicators may be requested",
        )

    modules: dict = {}
    missing: list[str] = []
    for name in wanted:
        if name == "rainfall":
            # Rainfall does not use the artefact store. The worker writes it into
            # the *product* cache -- ERA5's for a rainfall job, CHIRPS's for a
            # chirps job -- keyed by area and product. Reading the ERA5 cache by
            # the area alone served ERA5 to a reader whose job computed CHIRPS,
            # or nothing at all: a completed CHIRPS read came back "nothing has
            # been computed yet". Read the product the job recorded; a later
            # product submission is the one honoured (see jobs._job_product).
            product = (product or jobs._job_product(key) or "rainfall").strip().lower()
            context = await asyncio.to_thread(
                _rainfall_by_key, key, product,
                window_start=window_start, window_end=window_end)
            if context.get("status") != "ok":
                missing.append(name)
                continue
            modules[name] = _public_module(context)
            continue
        artefact = jobs.read_artefact(key, name)
        # An artefact that does not span the requested window must not answer
        # for it: the same rule as rainfall, because a narrower series served
        # via /context is the old window under the new window's label. Land
        # cover and its history use their year/series semantics instead of a
        # raw date comparison (see jobs.artefact_covers).
        if artefact is not None and not jobs.artefact_covers(
                artefact, name, window_start, window_end):
            missing.append(name)
            continue
        if not artefact or artefact.get("status") not in ("ok", "ready"):
            missing.append(name)
            continue
        modules[name] = _public_module(with_evidence(name, artefact))

    if not modules:
        raise HTTPException(
            status_code=404,
            detail=f"nothing has been computed for this area yet "
                   f"(missing or incomplete: {', '.join(missing) or 'unknown'})")

    # The same uniform measures the synchronous path ships, so a completed
    # offline reading shows a rainfall measure too rather than only a
    # synchronous one. No geometry rides with the key, so the area is unset;
    # the value, units, evidence and observed_through are what matter. Built
    # into a variable rather than inline in the dict literal so it is a plain
    # call -- it evaluated empty when written inline, which is its own trap.
    measures = _build_measures(
        modules.get("dem"), modules.get("landcover"), modules.get("rainfall"), None)
    summary = {
        **modules,
        "analysis": {"mode": "from computed artefacts", "datasets": sorted(modules)},
        "caveats": _caveats({"feature": {}}, modules.get("dem"),
                            modules.get("landcover"), modules.get("ndvi"),
                            modules.get("rainfall")),
        "measures": measures or None,
    }
    if missing:
        summary["caveats"].append(
            f"Not yet available: {', '.join(missing)}. The rest of the reading is "
            f"shown; the rest is still being computed.")
    return ContextResponse(summary=summary).model_dump(
        exclude_none=True, exclude_defaults=False)


# --------------------------------------------------
# COG TILES (cloud-native raster rendering)
# --------------------------------------------------
_TILE_ASSET_CACHE: dict[str, list[str]] = {}
_TILE_TRANSPARENT_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGBgAAAABQABpfZFQAAAAABJRU5ErkJggg=="
)
# Esri 10 m class colours, as RGBA for rio-tiler's colormap.
_LULC_RGBA = {
    1: (0, 0, 255, 255), 2: (0, 80, 0, 255), 4: (0, 150, 150, 255),
    5: (150, 100, 0, 255), 7: (200, 0, 50, 255), 8: (160, 160, 160, 255),
    9: (255, 255, 255, 255), 10: (0, 0, 200, 255), 11: (180, 220, 120, 255),
}


def _ramp(stops):
    """A 256-entry RGBA ramp from (position, (r, g, b)) stops."""
    cmap = {}
    for index in range(256):
        t = index / 255.0
        for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
            if p0 <= t <= p1:
                factor = (t - p0) / (p1 - p0) if p1 > p0 else 0.0
                cmap[index] = tuple(
                    int(round(c0[channel] + (c1[channel] - c0[channel]) * factor))
                    for channel in range(3)
                ) + (255,)
                break
    return cmap


# Terrain and vegetation ramps. The DEM is rescaled to 0-3000 m and NDVI to
# -1..1 before rendering; categorical land cover keeps its class colours.
_DEM_RGBA = _ramp([
    (0.0, (26, 58, 92)),
    (0.15, (46, 107, 58)),
    (0.35, (120, 150, 76)),
    (0.55, (168, 132, 74)),
    (0.75, (205, 190, 160)),
    (1.0, (245, 245, 245)),
])
# A sequential yellow-green ramp, not the old brown-to-teal diverging one.
# It keeps a monotonic lightness direction, so low vegetation is visible to
# colour-blind readers as well as to everyone else, and green means vegetation.
_NDVI_RGBA = _ramp([
    (0.0, (120, 84, 46)),
    (0.18, (196, 158, 90)),
    (0.38, (231, 224, 160)),
    (0.55, (180, 218, 140)),
    (0.72, (103, 183, 97)),
    (0.88, (43, 129, 68)),
    (1.0, (8, 77, 44)),
])


def _geometry_of(geojson: Any) -> Optional[dict]:
    """Return the whole validated study geometry, never just feature zero.

    Tile URLs on the synchronous path carry GeoJSON.  A FeatureCollection is a
    perfectly valid way to represent islands or several drawn polygons; taking
    its first feature exposed data outside every other feature's AOI.  Reuse the
    same union-and-validation gate used for analysis so rendering and statistics
    have exactly the same spatial contract.
    """
    if not isinstance(geojson, dict):
        raise HTTPException(status_code=422, detail="geom must be a GeoJSON polygon")
    return canonicalize_geojson(geojson)["geometry"]


def _read_tile_image(hrefs: list[str], z: int, x: int, y: int):
    """Read one tile for a single year, mosaicking sources at low zoom."""
    from rio_tiler.io import COGReader
    from rio_tiler.mosaic import mosaic_reader

    def read(asset: str, tx: int, ty: int, tz: int):
        signed = asset if asset.startswith("/") else planetary_computer.sign(asset)
        with COGReader(signed) as cog:
            return cog.tile(tx, ty, tz)

    if len(hrefs) > 1:
        try:
            image, _ = mosaic_reader(hrefs, read, x, y, z,
                                     allowed_exceptions=(Exception,))
            return image
        except Exception:
            return None
    for href in hrefs:
        try:
            return read(href, x, y, z)
        except Exception:
            continue
    return None


def _valid_mask(image, shape):
    mask = image.array.mask
    if mask is np.ma.nomask:
        return np.ones(shape, dtype=bool)
    mask_array = np.asarray(mask)
    if mask_array.ndim == 3:
        mask_array = mask_array[0]
    return ~mask_array


def _change_tile_png(from_hrefs: list[str], to_hrefs: list[str], z: int, x: int, y: int,
                     geometry: Optional[dict] = None) -> bytes:
    """Changed pixels only, coloured by their destination class.

    Stable land is transparent so the basemap supplies the "where"; the class
    colour supplies the "to what". A change map that paints every stable pixel
    hides the only thing it is trying to show.
    """
    import numpy as np
    from rio_tiler.models import ImageData
    from rasterio.features import geometry_mask
    from rasterio.transform import from_bounds as _from_bounds
    from rasterio.warp import transform_geom as _transform_geom

    from_image = _read_tile_image(from_hrefs, z, x, y)
    to_image = _read_tile_image(to_hrefs, z, x, y)
    if from_image is None or to_image is None:
        return _TILE_TRANSPARENT_PNG
    try:
        from_array = np.ma.filled(from_image.array[0], 0).astype("int16")
        to_array = np.ma.filled(to_image.array[0], 0).astype("int16")
        shape = from_array.shape
        valid = _valid_mask(from_image, shape) & _valid_mask(to_image, shape)
        if geometry:
            projected = _transform_geom(CRS.from_epsg(4326), "EPSG:3857", geometry)
            inside = geometry_mask([projected], out_shape=shape,
                                   transform=_from_bounds(*from_image.bounds, shape[1], shape[0]),
                                   invert=True)
            valid &= inside
        changed = valid & (from_array != to_array) & (to_array > 0)
        if not changed.any():
            return _TILE_TRANSPARENT_PNG
        # A single high-contrast change colour reads over imagery. Colouring by
        # destination class made tree regrowth dark green and rangeland light
        # green, both of which disappeared into the satellite basemap.
        changed_class = np.ones_like(to_array, dtype="uint8")
        masked = np.ma.masked_array(changed_class, mask=~changed)
        output = ImageData(masked[None, :, :], bounds=from_image.bounds, crs=from_image.crs)
        return output.render(colormap={1: (255, 122, 69, 255)}, add_mask=True)
    except Exception:
        return _TILE_TRANSPARENT_PNG


def _majority_filter(image, passes: int = 1):
    """Remove single-pixel class speckle without moving class boundaries.

    A 10 m categorical raster at z8-z9 is mostly texture at the screen scale.
    A 3x3 majority filter is a cartographic generalisation: it keeps the major
    patches and drops isolated class pixels. Only the display raster is changed;
    zonal statistics keep the native classification.
    """
    data = np.asarray(image.array[0])
    mask = image.array.mask
    if mask is np.ma.nomask:
        valid = np.ones(data.shape, dtype=bool)
    else:
        mask_array = np.asarray(mask)
        if mask_array.ndim == 3:
            mask_array = mask_array[0]
        valid = ~mask_array
    if not valid.any():
        return image
    classes = np.unique(data[valid])
    if classes.size < 2:
        return image
    out = data.copy()
    for _ in range(max(1, passes)):
        padded = np.pad(out, 1, mode="edge")
        padded_valid = np.pad(valid, 1, constant_values=False)
        counts = np.zeros((classes.size,) + out.shape, dtype=np.uint8)
        for dy in range(3):
            for dx in range(3):
                patch = padded[dy:dy + out.shape[0], dx:dx + out.shape[1]]
                window_valid = padded_valid[dy:dy + out.shape[0], dx:dx + out.shape[1]]
                for index, klass in enumerate(classes):
                    counts[index] += (patch == klass) & window_valid
        majority = classes[np.argmax(counts, axis=0)]
        out = np.where(valid, majority, out)
    result = np.ma.masked_array(out, mask=~valid)
    image.array = result.reshape(image.array.shape)
    return image


def _stretch_for(indicator: str,
                 stretch: Optional[tuple[float, float]] = None) -> tuple[float, float]:
    if stretch and all(math.isfinite(value) for value in stretch) and stretch[1] > stretch[0]:
        return stretch
    return (0.0, 3000.0) if indicator == "dem" else (-1.0, 1.0)


def _parse_stretch(indicator: str,
                   min_value: Optional[float], max_value: Optional[float]
                   ) -> Optional[tuple[float, float]]:
    if indicator not in ("dem", "ndvi"):
        return None
    if min_value is None and max_value is None:
        return None
    if min_value is None or max_value is None:
        raise HTTPException(status_code=422, detail="min and max must be supplied together")
    if not math.isfinite(min_value) or not math.isfinite(max_value) or max_value <= min_value:
        raise HTTPException(status_code=422, detail="min must be less than max")
    return (min_value, max_value)


def _stretch_token(stretch: Optional[tuple[float, float]]) -> str:
    return f"{stretch[0]:.4f}:{stretch[1]:.4f}" if stretch else ""


def _render_tile_png(hrefs: list[str], indicator: str, z: int, x: int, y: int,
                    geometry: Optional[dict] = None,
                    stretch: Optional[tuple[float, float]] = None) -> bytes:
    """Render one XYZ tile from the source COGs.

    rio-tiler reads the COG overview that matches the zoom, so a 16,000 km2 AOI
    pans and zooms without re-reading 10 m native pixels. The signed URL is
    created per request, so an expired token is never served to the browser.

    At low zoom a tile spans several source COGs; they are mosaicked so the tile
    is not limited to the first source that overlaps it. At high zoom one source
    covers the tile and is read directly.

    Clipping is the rio-tiler pattern: rasterize the AOI onto the tile grid, set
    it as the image mask, and render with the mask as alpha. No Pillow, no full
    float64 copy. The mask also keeps nodata transparent.
    """
    from rio_tiler.io import COGReader

    def read(asset: str, tx: int, ty: int, tz: int):
        signed = asset if asset.startswith("/") else planetary_computer.sign(asset)
        with COGReader(signed) as cog:
            return cog.tile(tx, ty, tz)

    image = None
    if z <= 9 and len(hrefs) > 1:
        from rio_tiler.mosaic import mosaic_reader
        try:
            image, _ = mosaic_reader(hrefs, read, x, y, z,
                                     allowed_exceptions=(Exception,))
        except Exception:
            image = None
    if image is None:
        for href in hrefs:
            try:
                image = read(href, x, y, z)
                break
            except Exception:
                continue
    if image is None or image.array.size == 0:
        return _TILE_TRANSPARENT_PNG

    try:
        if indicator in ("dem", "ndvi"):
            low, high = _stretch_for(indicator, stretch)
            image = image.rescale([(low, high)], [(0, 255)])
        if geometry:
            from rasterio.features import geometry_mask
            from rasterio.transform import from_bounds as _from_bounds
            from rasterio.warp import transform_geom as _transform_geom
            projected = _transform_geom(CRS.from_epsg(4326), "EPSG:3857", geometry)
            transform = _from_bounds(*image.bounds, 256, 256)
            inside = geometry_mask([projected], out_shape=(256, 256),
                                   transform=transform, invert=True)
            outside = ~inside
            if image.array.mask is not np.ma.nomask:
                mask_array = np.asarray(image.array.mask)
                if mask_array.ndim == 3:
                    mask_array = mask_array[0]
                outside = outside | mask_array
            image.array.mask = np.broadcast_to(outside, image.array.shape)
        if indicator in ("landcover", "landcover_history"):
            if z <= 9:
                image = _majority_filter(image)
            return image.render(colormap=_LULC_RGBA, add_mask=True)
        if indicator == "dem":
            return image.render(colormap=_DEM_RGBA, add_mask=True)
        return image.render(colormap=_NDVI_RGBA, add_mask=True)
    except Exception:
        return _TILE_TRANSPARENT_PNG


# Tiles are immutable for a computed area, so repeated pans and shared links
# should never pay for another COG read. The cache is deliberately small and
# process-local: PNGs are already compressed, and a bounded read-through cache
# is enough to make revisits instant without growing without limit.
_TILE_CACHE: "OrderedDict[tuple, bytes]" = OrderedDict()
_TILE_CACHE_LOCK = threading.Lock()
_TILE_CACHE_MAX = 1536


def _geometry_hash(geometry: dict) -> str:
    payload = json.dumps(geometry, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=12).hexdigest()


_GEOM_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_GEOM_CACHE_MAX = 64


def _geometry_from_param(raw: str) -> dict:
    """Parse the AOI once per tile request, not once per rendered tile."""
    digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=12).hexdigest()
    with _TILE_CACHE_LOCK:
        cached = _GEOM_CACHE.get(digest)
        if cached is not None:
            _GEOM_CACHE.move_to_end(digest)
            return cached
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="geom must be valid GeoJSON") from exc
    geometry = _geometry_of(parsed)
    with _TILE_CACHE_LOCK:
        _GEOM_CACHE[digest] = geometry
        _GEOM_CACHE.move_to_end(digest)
        while len(_GEOM_CACHE) > _GEOM_CACHE_MAX:
            _GEOM_CACHE.popitem(last=False)
    return geometry


def _cached_tile_png(key: tuple, hrefs: list[str], indicator: str,
                     z: int, x: int, y: int, geometry: Optional[dict],
                     stretch: Optional[tuple[float, float]] = None) -> bytes:
    with _TILE_CACHE_LOCK:
        cached = _TILE_CACHE.get(key)
        if cached is not None:
            _TILE_CACHE.move_to_end(key)
            return cached
    png = _render_tile_png(hrefs, indicator, z, x, y, geometry, stretch)
    # A transient source failure returns the 1x1 fallback. Caching that would
    # turn one bad read into a permanently blank tile.
    if png != _TILE_TRANSPARENT_PNG:
        with _TILE_CACHE_LOCK:
            _TILE_CACHE[key] = png
            _TILE_CACHE.move_to_end(key)
            while len(_TILE_CACHE) > _TILE_CACHE_MAX:
                _TILE_CACHE.popitem(last=False)
    return png


def _validate_year(year: Optional[int]) -> None:
    """Keep a year to the range the archives can answer.

    ``year`` used to go straight into a STAC search, so an arbitrary integer
    bought a network round-trip and a distinctive error. Landsat starts in 1972
    and the earliest MODIS composite is 2000-02; nothing can answer 12026.
    """
    if year is None:
        return
    current = datetime.datetime.now(datetime.UTC).year
    if year < 1972 or year > current + 1:
        raise HTTPException(status_code=422, detail="year is outside the archive")


def _validate_tile_index(z: int, x: int, y: int) -> None:
    """Reject a tile address no source can have.

    z=-1 or z=30/x=999999999 used to reach rio-tiler, fail inside it, and come
    back as a blank 1x1 PNG with a year-long immutable cache header -- so one
    transient upstream failure was cached permanently by every browser. A 404
    before the source is touched is both truthful and uncacheable.
    """
    if not isinstance(z, int) or z < 0 or z > 22:
        raise HTTPException(status_code=404, detail="no such tile zoom")
    limit = 1 << z
    if not (0 <= x < limit) or not (0 <= y < limit):
        raise HTTPException(status_code=404, detail="no such tile")


def _tile_headers(png: bytes, *, immutable: bool = True) -> dict[str, str]:
    if png == _TILE_TRANSPARENT_PNG:
        return {"Cache-Control": "no-store"}
    return {"Cache-Control": ("public, max-age=31536000, immutable"
                              if immutable else "public, max-age=86400")}


def _tile_geometry(geom: Optional[str], area_key: Optional[str]) -> dict:
    """The outline for one tile, preferably from the short-lived area cache.

    A 73 KB GeoJSON in a query string is refused with 414 by nginx and by
    Cloudflare long before the backend sees it, so the map silently loses its
    overlay for a detailed boundary. The analysis writes the outline under its
    geometry hash and the layer is addressed by that key instead.
    """
    if area_key:
        import areacache

        saved = areacache.load(area_key)
        if saved is None:
            raise HTTPException(status_code=404,
                                detail="no stored outline for this area key")
        return saved["geometry"]
    if not geom:
        raise HTTPException(status_code=422,
                            detail="geom or area_key is required to render a safely clipped tile")
    return _geometry_from_param(geom)


@app.get("/tiles/bbox/{indicator}/{z}/{x}/{y}.png")
async def tile_png_bbox(indicator: str, z: int, x: int, y: int,
                        bbox: str, year: Optional[int] = None,
                        geom: Optional[str] = None,
                        area_key: Optional[str] = None,
                        min_value: Optional[float] = Query(None, alias="min"),
                        max_value: Optional[float] = Query(None, alias="max")):
    """Tiles for a synchronous read, addressed by its bounding box.

    The sync path computes on the fly and writes no artefact, so there is no
    cache key to look up. The bbox is enough to find the source COGs. NDVI is
    not available on this route because the composite is not persisted; the
    offline path writes it and uses the cache-key route.
    """
    _validate_tile_index(z, x, y)
    _validate_year(year)
    if indicator not in ("dem", "landcover", "landcover_history"):
        raise HTTPException(status_code=404, detail="no raster layer for this indicator")
    try:
        bounds = [float(value) for value in bbox.split(",")]
    except ValueError:
        raise HTTPException(status_code=422, detail="bbox must be minLon,minLat,maxLon,maxLat")
    if len(bounds) != 4:
        raise HTTPException(status_code=422, detail="bbox must be minLon,minLat,maxLon,maxLat")
    geometry = _tile_geometry(geom, area_key)
    stretch = _parse_stretch(indicator, min_value, max_value)

    asset_key = f"bbox:{bbox}:{indicator}:{year}"
    hrefs = _TILE_ASSET_CACHE.get(asset_key)
    if hrefs is None:
        assets = await _find_core_assets(
            bounds,
            need_dem=indicator == "dem",
            need_landcover=indicator in ("landcover", "landcover_history"),
            landcover_year=year,
        )
        hrefs = assets.get("dem" if indicator == "dem" else "landcover") or []
        if len(_TILE_ASSET_CACHE) > 100:
            _TILE_ASSET_CACHE.clear()
        _TILE_ASSET_CACHE[asset_key] = hrefs
    key = ("bbox", tuple(bounds), indicator, year, z, x, y,
           _geometry_hash(geometry), stretch)
    png = await asyncio.to_thread(
        _cached_tile_png, key, hrefs, indicator, z, x, y, geometry, stretch,
    )
    return Response(
        content=png,
        media_type="image/png",
        headers=_tile_headers(png, immutable=False),
    )


@app.get("/tiles/sync/{sync_key}/ndvi/{z}/{x}/{y}.png")
async def tile_png_sync_ndvi(sync_key: str, z: int, x: int, y: int,
                             geom: Optional[str] = None,
                             area_key: Optional[str] = None,
                             min_value: Optional[float] = Query(None, alias="min"),
                             max_value: Optional[float] = Query(None, alias="max")):
    """NDVI tiles for a synchronous read.

    The sync path writes the median composite to a tiled COG keyed by the
    geometry hash; this route reads that file and renders the requested tile.
    The path is derived from the key, never from client input.
    """
    _validate_tile_index(z, x, y)
    _validate_year(year)
    if not re.fullmatch(r"[0-9a-f]{32}", sync_key or ""):
        raise HTTPException(status_code=422, detail="sync key must be 32 hex characters")
    path = f"/app/.rainfall-cache/tiles/sync/{sync_key}/ndvi.tif"
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="NDVI raster not computed for this area")
    geometry = _tile_geometry(geom, area_key)
    stretch = _parse_stretch("ndvi", min_value, max_value)
    key = ("sync", sync_key, z, x, y, _geometry_hash(geometry), stretch)
    png = await asyncio.to_thread(
        _cached_tile_png, key, [path], "ndvi", z, x, y, geometry, stretch,
    )
    return Response(
        content=png,
        media_type="image/png",
        headers=_tile_headers(png, immutable=False),
    )


@app.get("/tiles/{cache_key}/landcover_change/{z}/{x}/{y}.png")
async def landcover_change_tile(cache_key: str, z: int, x: int, y: int,
                                from_year: int, to_year: int):
    """Where land cover changed between two annual maps, destination class colour."""
    _validate_tile_index(z, x, y)
    if not re.fullmatch(r"[0-9a-f]{32}", cache_key or ""):
        raise HTTPException(status_code=422, detail="cache_key must be 32 hex characters")
    _validate_year(from_year)
    _validate_year(to_year)
    if from_year >= to_year:
        raise HTTPException(status_code=422, detail="from_year must precede to_year")
    artefact = jobs.read_artefact(cache_key, "landcover_history")
    bbox = (artefact or {}).get("bbox")
    geometry = (artefact or {}).get("geometry")
    if not bbox or not geometry:
        raise HTTPException(status_code=404, detail="no safely clipped area for this cache key")
    hrefs = []
    for year in (from_year, to_year):
        key = f"{cache_key}:landcover:{year}"
        year_hrefs = _TILE_ASSET_CACHE.get(key)
        if year_hrefs is None:
            assets = await _find_core_assets(
                bbox, need_dem=False, need_landcover=True, landcover_year=year,
            )
            year_hrefs = assets.get("landcover") or []
            if len(_TILE_ASSET_CACHE) > 100:
                _TILE_ASSET_CACHE.clear()
            _TILE_ASSET_CACHE[key] = year_hrefs
        hrefs.append(year_hrefs)
    key = ("change", cache_key, from_year, to_year, z, x, y)
    png = await asyncio.to_thread(
        _cached_change_tile, key, hrefs[0], hrefs[1], z, x, y, geometry,
    )
    return Response(content=png, media_type="image/png",
                    headers=_tile_headers(png))


def _cached_change_tile(key: tuple, from_hrefs: list[str], to_hrefs: list[str],
                        z: int, x: int, y: int, geometry: dict) -> bytes:
    with _TILE_CACHE_LOCK:
        cached = _TILE_CACHE.get(key)
        if cached is not None:
            _TILE_CACHE.move_to_end(key)
            return cached
    png = _change_tile_png(from_hrefs, to_hrefs, z, x, y, geometry)
    if png != _TILE_TRANSPARENT_PNG:
        with _TILE_CACHE_LOCK:
            _TILE_CACHE[key] = png
            _TILE_CACHE.move_to_end(key)
            while len(_TILE_CACHE) > _TILE_CACHE_MAX:
                _TILE_CACHE.popitem(last=False)
    return png


@app.get("/tiles/{cache_key}/{indicator}/{z}/{x}/{y}.png")
async def tile_png(cache_key: str, indicator: str, z: int, x: int, y: int,
                   year: Optional[int] = None,
                   min_value: Optional[float] = Query(None, alias="min"),
                   max_value: Optional[float] = Query(None, alias="max")):
    """XYZ tiles for a computed area, rendered from the source COGs.

    The browser asks for tiles in WebMercator (EPSG:3857), the same grid Leaflet
    uses. Tiles are immutable per area/indicator/year, so nginx and the browser
    cache them; a pan/zoom only fetches the tiles it has not seen.
    """
    _validate_tile_index(z, x, y)
    _validate_year(year)
    if not re.fullmatch(r"[0-9a-f]{32}", cache_key or ""):
        raise HTTPException(status_code=422, detail="cache_key must be 32 hex characters")
    if indicator not in ("dem", "landcover", "landcover_history", "ndvi"):
        raise HTTPException(status_code=404, detail="no raster layer for this indicator")
    artefact = jobs.read_artefact(cache_key, indicator)
    bbox = (artefact or {}).get("bbox")
    geometry = (artefact or {}).get("geometry")
    if not bbox or not geometry:
        # A legacy artefact without its original polygon cannot be rendered
        # safely: showing its rectangular raster would break the AOI promise.
        raise HTTPException(status_code=404, detail="no safely clipped area for this cache key")
    stretch = _parse_stretch(indicator, min_value, max_value)

    if indicator == "ndvi":
        # The worker writes the median composite as a local tiled COG; no STAC
        # search is needed per tile.
        tile_path = (artefact or {}).get("tile_path")
        if not tile_path:
            raise HTTPException(status_code=404, detail="NDVI raster not computed for this area")
        hrefs = [tile_path]
    else:
        asset_key = f"{cache_key}:{indicator}:{year}"
        hrefs = _TILE_ASSET_CACHE.get(asset_key)
        if hrefs is None:
            assets = await _find_core_assets(
                bbox,
                need_dem=indicator == "dem",
                need_landcover=indicator in ("landcover", "landcover_history"),
                landcover_year=year,
            )
            hrefs = assets.get("dem" if indicator == "dem" else "landcover") or []
            if len(_TILE_ASSET_CACHE) > 100:
                _TILE_ASSET_CACHE.clear()
            _TILE_ASSET_CACHE[asset_key] = hrefs

    key = ("area", cache_key, indicator, year, z, x, y, stretch)
    png = await asyncio.to_thread(
        _cached_tile_png, key, hrefs, indicator, z, x, y, geometry, stretch,
    )
    return Response(
        content=png,
        media_type="image/png",
        headers=_tile_headers(png),
    )


@app.get("/pmtiles/{cache_key}/{indicator}/{z}/{x}/{y}.png")
async def pmtiles_tile(cache_key: str, indicator: str, z: int, x: int, y: int,
                       year: Optional[int] = None,
                       min_value: Optional[float] = Query(None, alias="min"),
                       max_value: Optional[float] = Query(None, alias="max")):
    """Low-zoom tiles from a pre-baked PMTiles archive; COG fallback above it.

    At low zoom the map only needs a small image; the PMTiles archive is built
    once from the AOI's COG overviews (using the same rio-tiler mask/render) and
    served from a single file. Above the cache zoom, the COG/rio-tiler path is
    used so the reader still gets real pixels.
    """
    _validate_tile_index(z, x, y)
    _validate_year(year)
    if not re.fullmatch(r"[0-9a-f]{32}", cache_key or ""):
        raise HTTPException(status_code=422, detail="cache_key must be 32 hex characters")
    if indicator not in ("dem", "landcover", "landcover_history", "ndvi"):
        raise HTTPException(status_code=404, detail="no raster layer for this indicator")
    artefact = jobs.read_artefact(cache_key, indicator)
    bbox = (artefact or {}).get("bbox")
    geometry = (artefact or {}).get("geometry")
    if not bbox or not geometry:
        raise HTTPException(status_code=404, detail="no safely clipped area for this cache key")
    stretch = _parse_stretch(indicator, min_value, max_value)
    if indicator == "ndvi":
        tile_path = (artefact or {}).get("tile_path")
        hrefs = [tile_path] if tile_path else []
    else:
        assets = await _find_core_assets(
            bbox,
            need_dem=indicator == "dem",
            need_landcover=indicator in ("landcover", "landcover_history"),
            landcover_year=year,
        )
        hrefs = assets.get("dem" if indicator == "dem" else "landcover") or []
    path = await asyncio.to_thread(
        pmtiles_cache.get_or_build, cache_key, indicator,
        bbox=bbox, geometry=geometry, hrefs=hrefs,
        render=lambda *args: _render_tile_png(*args, stretch=stretch),
        year=year, low_zoom_max=9, style=_stretch_token(stretch),
    )
    data = await asyncio.to_thread(pmtiles_cache.get_tile, path, z, x, y)
    if data:
        return Response(
            content=data,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )
    return await tile_png(cache_key, indicator, z, x, y, year)


@app.get("/analytics/summary")
async def analytics_summary(limit: int = 2000,
                            x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key")):
    """Aggregate view of recent usage, for whoever is looking after the service.

    Aggregates only. The per-event rows are deliberately not returned: a row
    carries a timestamp, a duration and an area band, and a long enough tail of
    them starts to describe a specific person even without any field that does.

    Requires X-Admin-Key: usage volume is business intelligence, so it is not
    published to whoever can reach the API.
    """
    require_admin_key(x_admin_key)
    import usage as _usage

    events = _usage.read_events()[-max(1, min(limit, 20000)):]
    summary = _usage.summarise(events)
    per_module: dict[str, dict[str, int]] = {}
    per_dataset: dict[str, int] = {}
    for event in events:
        for module, verdict in (event.get("outcomes") or {}).items():
            per_module.setdefault(module, {})
            per_module[module][verdict] = per_module[module].get(verdict, 0) + 1
        for dataset in event.get("datasets_requested") or []:
            per_dataset[dataset] = per_dataset.get(dataset, 0) + 1
    return {
        "analytics_enabled": _usage.analytics_enabled(),
        **summary,
        "by_module": {k: dict(sorted(v.items())) for k, v in sorted(per_module.items())},
        "datasets_requested": dict(sorted(per_dataset.items())),
        "window": {
            "from": events[0]["at"] if events else None,
            "to": events[-1]["at"] if events else None,
        },
        "note": (
            "Counts and percentiles only. Individual rows are not exposed, and no "
            "submitted geometry, raw area or full address is ever recorded."
        ),
    }


@app.get("/analytics")
async def analytics_state():
    """Whether this deployment records usage, so a caller can be told plainly."""
    enabled = usage.analytics_enabled()
    return {
        "analytics_enabled": enabled,
        "records": (
            None if not enabled
            else "dataset outcomes, durations, a coarse area band and a truncated "
                 "client prefix. No submitted geometry, no raw area, no full address."
        ),
        "opt_out": "Set ANALYTICS_DISABLED=1, or send Analytics-Do-Not-Track: true.",
    }


@app.get("/version")
async def get_version():
    return {
        "version": APP_VERSION,
        "optimizations": [
            "validated_multipolygon_aoi",
            "bounded_planetary_computer_search",
            "clip_before_ndvi_reduction",
            "synchronous_capacity_guardrails",
            "per_tile_statistic_accumulation",
            "latitude_aware_ndvi_grid",
            "all_nodata_guard",
            "separate_ndvi_concurrency_guard",
        ],
        # From the registry, so a partner reads one declaration rather than a
        # list that can fall out of step with the code that serves the data. The
        # previous hand-maintained `available_datasets` said nothing about
        # resolution, latency or the area over which a measure means anything,
        # which are the three things a reader needs in order to trust a number.
        "products": registry.describe_all(),
        "measures": registry.measures(),
        "available_datasets": sorted(AVAILABLE_DATASETS),
        "available_sensors": {
            sid: {
                "label": sn.label,
                "collection": sn.collection,
                "native_resolution_m": sn.native_res_m,
                "archive_start": sn.archive_start,
                "ndvi": "computed from bands" if sn.computes_ndvi else "product",
                "cloud_mask": sn.cloud_mask,
            }
            for sid, sn in sorted(SENSORS.items())
        },
        "default_sensor": "auto",
        "max_sync_bbox_km2": MAX_SYNC_BBOX_KM2,
        "max_landcover_bbox_km2": MAX_LANDCOVER_BBOX_KM2,
        "max_source_tiles": MAX_SOURCE_TILES,
        "max_pc_scenes": MAX_PC_SCENES,
        "max_concurrent_analyses": MAX_CONCURRENT_ANALYSES,
        "max_concurrent_ndvi": MAX_CONCURRENT_NDVI,
        # The synchronous path reads the composite at 20 m. It is not a property
        # of the service: the ladder reaches 60, 100 and 250 m for larger areas,
        # and a MODIS 250 m product is read at 250 m whatever the target says,
        # because a product cannot be resampled finer without inventing detail.
        "ndvi_resolution_m": 20,
        "ndvi_resolution_steps": [
            {"max_bbox_km2": 100.0, "resolution_m": 20},
            {"max_bbox_km2": 1000.0, "resolution_m": 60},
            {"max_bbox_km2": 10000.0, "resolution_m": 100},
        ],
        "coarsest_resolution_m": sensors.COARSEST_RESOLUTION_M,
        # Previously published as "not available until a durable asynchronous
        # worker is deployed". One is deployed, and it answers areas past the
        # synchronous cap at a coarser resolution. A partner reading this file
        # would have cited it.
        "large_area_mode": {
            "available": True,
            "how": "queue the area; the worker reads it at a coarser resolution "
                   "and records the resolution actually used",
            "queue_max_pending": jobs.MAX_PENDING_JOBS,
            "job_lease_seconds": jobs.JOB_LEASE_SECONDS,
        },
        # Enforced but previously unpublished, so a client could not know what
        # the service would accept.
        "max_geojson_bytes": MAX_GEOJSON_BYTES,
        "max_aoi_vertices": MAX_AOI_VERTICES,
        "analysis_raster_timeout_seconds": RASTER_TIMEOUT_SECONDS,
        "ndvi_timeout_seconds": NDVI_TIMEOUT_SECONDS,
        "asset_search_seconds": ASSET_SEARCH_SECONDS,
        "worker_interval_seconds": float(os.getenv("RAINFALL_WORKER_INTERVAL", "15")),
    }
