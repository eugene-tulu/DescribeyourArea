"""Monthly precipitation and drought anomaly from CHIRPS v3.0 or ERA5.

CHIRPS v3.0 (UCSB Climate Hazards Center, daily 0.05° via dynamical.org, CC-BY-4.0)
is the default product for land within 60°N–60°S; ERA5 remains the explicit
alternative and automatic fallback outside that domain.

ERA5 is read from the Earthmover Icechunk store on AWS Open Data, which is public
and needs no account or credentials. It is used in preference to the copy on the
Planetary Computer, which is the deprecated 1979-2020 subset and stale for
anything recent.

Why this is a precompute module and not part of the request path: reading a single
grid cell over the 30-year climatology takes about 20 seconds, against a whole
request budget of 20-30 seconds. The series is therefore computed offline, cached
by a hash of the study-area geometry, and the request path only ever reads the
cache.

Resolution is ERA5's 0.25 degrees, about 28 km. That is a landscape-to-regional
product, not a field survey, and every result reports how many grid cells the study
area actually covers so a caller can see when a small area resolves to one cell.
"""

from __future__ import annotations

import datetime
import hashlib
import math
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import rasterio as rio

from shapely.geometry import shape

# Bumping this invalidates every cached series, which is the point: a cached value
# must never outlive the code that produced it.
RAINFALL_PROCESSING_VERSION = "rainfall-monthly-3"

# WMO standard normal period, fixed so that "anomaly" means one thing forever.
CLIMATOLOGY_START = "1991-01-01"
CLIMATOLOGY_END = "2020-12-31"

# A month is dropped unless at least this fraction of its hours are finite.
MIN_MONTH_COVERAGE = 0.8
# A month below this is flagged rather than dropped. Near-zero months over a cell
# whose climatology is clearly wetter are usually real extremes, and hiding them
# would defeat the point of the product, so they are surfaced for review.
SUSPECT_MONTH_MM = 0.5

ERA5_BUCKET = "earthmover-icechunk-era5"
ERA5_PREFIX = "icechunkV2"
ERA5_REGION = "us-east-1"
ERA5_GROUP = "single/temporal"
ERA5_DOI = "10.24381/cds.adbb2d47"
ERA5_CITATION = (
    "ERA5 hourly data on single levels from 1940 to present, Copernicus Climate "
    "Change Service Climate Data Store. https://doi.org/10.24381/cds.adbb2d47. "
    "Analysis-ready edition: Earthmover Icechunk ERA5, CC-BY 4.0, "
    "https://registry.opendata.aws/earthmover-era5/"
)
ERA5_GRID_DEGREES = 0.25
ERA5_SOURCE = "ERA5 (Earthmover Icechunk edition)"


# --------------------------------------------------------------------------
# Cache locations and keys
# --------------------------------------------------------------------------

def cache_dir() -> Path:
    return Path(os.getenv("RAINFALL_CACHE_DIR", ".rainfall-cache")).expanduser()


# Optional object-store backing, so the portfolio is a published artefact rather
# than something baked into the image. S3-compatible, which DigitalOcean Spaces
# is. Unset means everything stays local and every remote operation is a no-op.
#
#   RAINFALL_CACHE_S3_URI=s3://my-bucket/geocontextualize/rainfall
#   RAINFALL_S3_ENDPOINT=https://nyc3.digitaloceanspaces.com
#   RAINFALL_S3_REGION=nyc3
#
# The request path reads locally first and only consults the remote on a miss, so
# a cache hit never pays a network round trip and the hot path has no new failure
# mode.
REMOTE_URI_ENV = "RAINFALL_CACHE_S3_URI"
REMOTE_ENDPOINT_ENV = "RAINFALL_S3_ENDPOINT"
REMOTE_REGION_ENV = "RAINFALL_S3_REGION"


def remote_prefix() -> Optional[str]:
    """Bucket and key prefix from the configured URI, or None."""
    uri = (os.getenv(REMOTE_URI_ENV) or "").strip()
    if not uri:
        return None
    if not uri.startswith("s3://"):
        raise ValueError(f"{REMOTE_URI_ENV} must start with s3://, got {uri!r}")
    remainder = uri[len("s3://"):].strip("/")
    if not remainder:
        raise ValueError(f"{REMOTE_URI_ENV} is missing a bucket name")
    return remainder


def _normalise_endpoint(endpoint: Optional[str], bucket: str) -> Optional[str]:
    """Accept either form of a Spaces endpoint.

    DigitalOcean documents both ``https://<bucket>.fra1.digitaloceanspaces.com``
    and ``https://fra1.digitaloceanspaces.com``. boto3 puts the bucket in the
    hostname itself, so feeding it the first form requests
    ``<bucket>.fra1.digitaloceanspaces.com/<bucket>/...`` and fails with
    ``NoSuchKey``. Stripping a leading bucket leaves boto3 to add it back, so both
    spellings work.
    """
    if not endpoint:
        return None
    host = endpoint.split("://", 1)[-1].strip("/")
    for suffix in (".digitaloceanspaces.com",):
        if host.endswith(suffix):
            head = host[: -len(suffix)]
            if head == bucket:
                host = f"{region_hint()}{suffix}"
                break
            if head.startswith(f"{bucket}."):
                head = head[len(bucket) + 1:]
                host = f"{head}{suffix}" if head else f"{suffix.lstrip('.')}"
                break
    scheme = endpoint.split("://", 1)[0] if "://" in endpoint else "https"
    return f"{scheme}://{host}"


def region_hint() -> str:
    return (os.getenv(REMOTE_REGION_ENV) or "us-east-1").strip()


def credentials_for(bucket: str) -> dict:
    """Static S3 credentials for ``bucket``, or anonymous access.

    Only the ``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY`` pair is honoured,
    which is what the rest of this module already assumes. A public bucket with no
    keys configured is reachable, so a store on a public bucket needs no secrets.
    """
    access = (os.getenv("AWS_ACCESS_KEY_ID") or "").strip()
    secret = (os.getenv("AWS_SECRET_ACCESS_KEY") or "").strip()
    if not access or not secret:
        return {"anonymous": True}
    return {"access_key_id": access, "secret_access_key": secret}


def _s3_client():
    """A boto3 S3 client pointed at the configured endpoint, or None."""
    prefix = remote_prefix()
    if prefix is None:
        return None
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=_normalise_endpoint(os.getenv(REMOTE_ENDPOINT_ENV) or None, _bucket()),
        region_name=region_hint() or "us-east-1",
        # Path-style keeps the request valid whichever endpoint spelling is used.
        config=Config(signature_version="s3v4"),
    )


def _bucket() -> str:
    return remote_prefix().split("/", 1)[0]


def _key_prefix() -> str:
    """Key prefix inside the bucket, with the bucket name stripped off."""
    parts = remote_prefix().split("/", 1)
    return parts[1] if len(parts) > 1 else ""


def _remote_key(name: str) -> str:
    """Object key for a name, relative to the bucket. The bucket is not part of
    the key, so it must be stripped from the configured prefix."""
    prefix = _key_prefix().strip("/")
    return f"{prefix}/{name}" if prefix else name


def series_object(key: str, product: str = "rainfall") -> str:
    suffix = "" if (product or "rainfall") == "rainfall" else f"-{product}"
    return f"series/{key}{suffix}.json"


def publish(key: str, product: str = "rainfall") -> bool:
    """Upload one cached series. Reports whether it reached the store.

    Never raises. The series is already written locally by the time this runs, so
    a store outage must not turn a completed computation into a failed one; the
    caller records that the upload did not happen and the next deploy's pull
    reconciles it.
    """
    if remote_prefix() is None:
        return False
    path = cache_path(key, product)
    if not path.exists():
        return False
    try:
        _s3_client().upload_file(str(path), _bucket(), _remote_key(series_object(key, product)))
    except Exception:  # noqa: BLE001 - an upload failure is not a compute failure
        return False
    return True


def forget(key: str) -> dict:
    """Remove a series from local disk and, when configured, from the store.

    Both. A deletion request that only cleared the local copy would leave the
    published artefact sitting in the bucket, which is the copy that outlives a
    redeploy. Every key-derived local path is removed too: the previous version
    deleted only the default product's JSON and left the CHIRPS series, the NDVI
    GeoTIFF and the PMTiles archive behind, so a "forgotten" area was still
    readable from all three.
    """
    paths = [cache_path(key, product) for product in ("rainfall", "chirps")]
    local = any(path.exists() for path in paths)
    for path in paths:
        if path.exists():
            path.unlink()

    removed_tiles = False
    tiles = cache_dir() / "tiles" / key
    if tiles.exists():
        import shutil

        shutil.rmtree(tiles, ignore_errors=True)
        removed_tiles = not tiles.exists()

    remote = False
    if remote_prefix() is not None:
        try:
            client = _s3_client()
            bucket = _bucket()
            for remote_product in ("rainfall", "chirps"):
                try:
                    client.delete_object(
                        Bucket=bucket,
                        Key=_remote_key(series_object(key, remote_product)),
                    )
                    remote = True
                except Exception:  # noqa: BLE001 - one product may not exist
                    continue
        except Exception:  # noqa: BLE001 - report the local outcome regardless
            remote = False
    return {"local": local or removed_tiles, "remote": remote,
            "remote_configured": remote_prefix() is not None}


def fetch(key: str, attempts: int = 2, product: str = "rainfall") -> Optional[dict]:
    """Pull one series from the remote and cache it locally. Returns it, or None.

    A genuine miss and a transport failure must be told apart. Swallowing both
    makes a momentary network blip look exactly like "this area has no series",
    which is a wrong answer to a user rather than an absent one, so a read is
    retried before it is believed.
    """
    if remote_prefix() is None:
        return None
    client = _s3_client()
    bucket, object_key = _bucket(), _remote_key(series_object(key, product))

    payload = None
    for attempt in range(max(1, attempts)):
        try:
            response = client.get_object(Bucket=bucket, Key=object_key)
            payload = json.loads(response["Body"].read())
            break
        except Exception as exc:
            if _is_missing(exc):
                return None  # the object genuinely is not there
            if attempt + 1 < attempts:
                time.sleep(0.2 * (2 ** attempt))
                continue
            return None
    if payload is None:
        return None
    if payload.get("processing_version") != RAINFALL_PROCESSING_VERSION:
        return None
    write_cache(key, payload, product)
    return payload


def _is_missing(exc: Exception) -> bool:
    """True when the store says the object does not exist, rather than failing."""
    response = getattr(exc, "response", None) or {}
    code = str((response.get("Error") or {}).get("Code") or "")
    if code in {"NoSuchKey", "404", "NotFound", "NoSuchBucket"}:
        return True
    return type(exc).__name__ in {"NoSuchKey", "KeyError", "FileNotFoundError"}


def geometry_hash(geojson_geom: dict) -> str:
    """Stable key for a study area."""
    canonical = json.dumps(geojson_geom, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def cellset_key(grid: dict, start: str, end: str, product: str = "rainfall") -> str:
    """Identity of a read: which cells, over which window, from which product.

    The product belongs here for the same reason it belongs in the series cache
    key: without it a CHIRPS read is served ERA5's cells, so the series is built
    from the wrong raster and reports a grid it was never read at. The cells are
    the data; two products over the same cells are two different datasets.
    """
    canonical = json.dumps({
        "product": (product or "rainfall").strip().lower(),
        "version": RAINFALL_PROCESSING_VERSION,
        "lon": [round(v, 4) for v in grid["longitudes"]],
        "lat": [round(v, 4) for v in grid["latitudes"]],
        "mask": _chirps_grid_cache_key(grid),
        "start": start,
        "end": end,
    }, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


# --------------------------------------------------------------------------
# Reading ERA5
# --------------------------------------------------------------------------

_DATASET = None


def _open_temporal():
    import icechunk
    import xarray as xr

    storage = icechunk.s3_storage(
        bucket=ERA5_BUCKET,
        prefix=ERA5_PREFIX,
        region=ERA5_REGION,
        anonymous=True,
    )
    repo = icechunk.Repository.open(storage)
    session = repo.readonly_session("main")
    return xr.open_zarr(session.store, group=ERA5_GROUP, consolidated=False, chunks=None)


def _dataset_handle():
    """Open the ERA5 store once per process; opening it costs several seconds."""
    global _DATASET
    if _DATASET is None:
        _DATASET = _open_temporal()
    return _DATASET


def _invalidate_process_caches() -> None:
    """Drop cached dataset handles (used by tests and by process resets)."""
    global _DATASET
    _DATASET = None
    with _CHIRPS_LOCK:
        _CHIRPS_HANDLES.clear()


def _grid(dataset, bbox: list[float]) -> dict:
    """ERA5 cells whose centres fall within the study area's bounding box.

    Nearest-cell assignment, not an area-weighted integral. The cell count is
    reported with every result so a caller can see when a small area resolves to
    a single cell.
    """
    lons = [float(v) for v in dataset["longitude"].values]
    lats = [float(v) for v in dataset["latitude"].values]
    lon_step = abs(lons[1] - lons[0]) if len(lons) > 1 else ERA5_GRID_DEGREES
    lat_step = abs(lats[1] - lats[0]) if len(lats) > 1 else ERA5_GRID_DEGREES

    lo, hi = min(bbox[0], bbox[2]), max(bbox[0], bbox[2])
    south, north = min(bbox[1], bbox[3]), max(bbox[1], bbox[3])
    # ERA5 stores longitude as 0..360 while GeoJSON boundaries are -180..180.
    # Without this shift every western-hemisphere study area looked empty and
    # failed with "does not intersect the ERA5 grid" (South America, for one).
    grid_wraps = bool(lons) and min(lons) >= 0 and max(lons) > 180
    if grid_wraps and not (0 <= lo and hi <= 360):
        lo_wrapped, hi_wrapped = lo % 360, hi % 360
        ranges = [(lo_wrapped, 360.0), (0.0, hi_wrapped)] if lo_wrapped > hi_wrapped else [(lo_wrapped, hi_wrapped)]
    else:
        ranges = [(lo, hi)]
    selected_lons = [
        v for v in lons
        if any(a - lon_step / 2 <= v <= b + lon_step / 2 for a, b in ranges)
    ]
    return {
        "longitudes": selected_lons,
        "latitudes": [v for v in lats if south - lat_step / 2 <= v <= north + lat_step / 2],
        "lon_step": lon_step,
        "lat_step": lat_step,
    }


def _monthly_cell_totals(dataset, grid, start, end):
    """Monthly per-cell totals in mm.

    Returns ``(labels, array[month, latitude, longitude], coverage)``.

    ERA5 ``tp`` is an hourly accumulation in metres, so hours must be summed into
    months, and the cells must be kept separate: averaging cells is a study-area
    decision, and doing it here would force one ERA5 read per study area instead of
    one per portfolio.

    Each hour contributes one row of per-cell values, so cells stay independent and
    months stay aligned with the source time axis. A month is kept only when most of
    its hours are present *and* finite; averaging the few surviving hours of a
    mostly-missing month would give a confident, citable and completely wrong total.
    """
    import numpy as np

    selection = dataset["tp"].sel(
        longitude=grid["longitudes"],
        latitude=grid["latitudes"],
        method="nearest",
    ).sel(valid_time=slice(start, end))
    values = selection.load().values
    empty = {
        "expected_hours": 0, "valid_hours": 0, "months_kept": 0,
        "months_dropped": [], "min_coverage": MIN_MONTH_COVERAGE,
    }
    if values.size == 0:
        return [], np.zeros((0, 0, 0), dtype="float32"), empty

    times = np.asarray(selection["valid_time"].values)
    count = min(values.shape[0], times.shape[0])
    nlat, nlon = values.shape[1], values.shape[2]

    # One row per hour holding every cell, in millimetres.
    flat = values[:count].reshape(count, -1).astype("float32") * 1000.0
    finite = np.isfinite(flat).all(axis=1)

    # Collect the hour indices belonging to each month first, then index once.
    # Accumulating a running list per month and indexing it by its own length
    # silently reads the wrong hours for every month after the first.
    positions_by_month: dict[str, list[int]] = {}
    for position in range(count):
        text = str(times[position])
        positions_by_month.setdefault(f"{text[:4]}-{text[5:7]}", []).append(position)

    kept, dropped, rows = [], [], []
    for label, positions in sorted(positions_by_month.items()):
        valid = sum(1 for position in positions if finite[position])
        coverage = valid / len(positions) if positions else 0.0
        if coverage < MIN_MONTH_COVERAGE:
            dropped.append({
                "month": label,
                "valid_hours": valid,
                "expected_hours": len(positions),
                "coverage": round(coverage, 3),
            })
            continue
        usable = [position for position in positions if finite[position]]
        if not usable:
            continue
        rows.append(flat[usable].sum(axis=0).reshape(nlat, nlon))
        kept.append(label)

    array = (np.stack(rows).astype("float32") if rows
             else np.zeros((0, nlat, nlon), dtype="float32"))
    report = {
        "expected_hours": count,
        "valid_hours": int(finite.sum()),
        "months_kept": len(kept),
        "months_dropped": dropped,
        "min_coverage": MIN_MONTH_COVERAGE,
    }
    return kept, array, report


def read_cell_monthly(grid: dict, start: str, end: str, source=None,
                      product: str = "rainfall"):
    """Read a cell set once, memoised on disk.

    ``product`` names the reader for the cache key. A callable cannot: it carries
    no name, and a cache key built without one is a key both products share.
    """
    import numpy as np

    if product == "rainfall" and source is not None:
        product = "chirps" if source is chirps_cell_monthly else product
    key = cellset_key(grid, start, end, product)
    path = cache_dir() / "cells" / f"{key}.npz"
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as blob:
                if str(blob["version"]) == RAINFALL_PROCESSING_VERSION:
                    return (
                        [str(v) for v in blob["labels"]],
                        blob["matrix"],
                        json.loads(str(blob["coverage"])),
                    )
        except (OSError, ValueError, KeyError):
            pass

    # Both readers return the same three values, so the cache is written for
    # either. This used to return early for a supplied source, which meant the
    # cache was checked for CHIRPS and never populated: the key was product-aware
    # from 31c3ca8, but only ERA5 ever wrote an entry, so every CHIRPS job
    # re-read every month and the cache reported a hit rate that was never true.
    if source is not None:
        labels, matrix, coverage = source(grid, start, end)
    else:
        labels, matrix, coverage = _monthly_cell_totals(
            _dataset_handle(), grid, start, end)

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    # numpy appends ".npz" to a *path* that lacks it, which would break the atomic
    # rename, so write through an open handle instead.
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            version=np.array(RAINFALL_PROCESSING_VERSION),
            labels=np.array(labels),
            matrix=matrix,
            coverage=np.array(json.dumps(coverage)),
        )
    temporary.replace(path)
    return labels, matrix, coverage


def union_grid(geometries) -> dict:
    """Smallest cell set covering every study area, for one read serving all."""
    dataset = _dataset_handle()
    grids = []
    for geom in geometries:
        minx, miny, maxx, maxy = shape(geom).bounds
        grids.append(_grid(dataset, [float(minx), float(miny), float(maxx), float(maxy)]))
    return {
        "longitudes": sorted({v for g in grids for v in g["longitudes"]}),
        "latitudes": sorted({v for g in grids for v in g["latitudes"]}),
        "lon_step": grids[0]["lon_step"],
        "lat_step": grids[0]["lat_step"],
    }


class UnionReader:
    """Reads one wide region and slices it down to each study area's cells.

    A portfolio of adjacent areas would otherwise pay the ~20 s ERA5 read once per
    area. Reading the union of their cells once is the difference between one read
    and one per area: for the 21 Northern Rangelands Trust conservancies, 48 s in
    total rather than roughly 16 minutes.
    """

    def __init__(self, grid: dict):
        self.grid = grid

    def __call__(self, grid: dict, start: str, end: str):
        labels, matrix, coverage = read_cell_monthly(self.grid, start, end)
        try:
            rows = [self.grid["latitudes"].index(v) for v in grid["latitudes"]]
            cols = [self.grid["longitudes"].index(v) for v in grid["longitudes"]]
        except ValueError as exc:
            raise ValueError("study area needs cells outside the precomputed union") from exc
        return labels, matrix[:, rows][:, :, cols], coverage


# --------------------------------------------------------------------------
# Anomaly arithmetic
# --------------------------------------------------------------------------

def monthly_climatology(series: dict[str, float], start: str, end: str) -> dict[str, float]:
    """Mean value per calendar month over the baseline period."""
    buckets: dict[str, list[float]] = {}
    for label, value in series.items():
        month = label.split("-")[1]
        if start[:4] <= label.split("-")[0] <= end[:4]:
            buckets.setdefault(month, []).append(value)
    return {
        month: sum(values) / len(values)
        for month, values in sorted(buckets.items())
        if values
    }


def anomalies(series: dict[str, float], climatology: dict[str, float]) -> list[dict[str, Any]]:
    """Per-month deviation from the climatological mean for the same month."""
    import math

    out: list[dict[str, Any]] = []
    for label, value in sorted(series.items()):
        month = label.split("-")[1]
        if month not in climatology:
            continue
        # A month that could not be read is absent, not a number that is not a
        # number. CHIRPS's published archive has holes, so a NaN reached the
        # payload and took the whole response with it -- a 500 over one missing
        # month, on a series that was otherwise fine.
        if value is None or not math.isfinite(value):
            continue
        normal = climatology[month]
        row = {
            "month": label,
            "precip_mm": round(value, 1),
            "normal_mm": round(normal, 1),
            "anomaly_mm": round(value - normal, 1),
            "anomaly_pct": round((value - normal) / normal * 100.0, 1) if normal else None,
        }
        if value < SUSPECT_MONTH_MM and normal > 5.0:
            row["suspect"] = "near_zero_month_worth_review"
        out.append(row)
    return out


def rolling_totals(rows: list[dict[str, Any]], months: int) -> list[dict[str, Any]]:
    """Trailing totals over a window, reported with the window's own percentage."""
    out: list[dict[str, Any]] = []
    for index in range(months - 1, len(rows)):
        window = rows[index - months + 1: index + 1]
        total = sum(row["precip_mm"] for row in window)
        normal = sum(row["normal_mm"] for row in window)
        out.append({
            "ending": window[-1]["month"],
            "months": months,
            "precip_mm": round(total, 1),
            "normal_mm": round(normal, 1),
            "anomaly_mm": round(total - normal, 1),
            "anomaly_pct": round((total - normal) / normal * 100.0, 1) if normal else None,
        })
    return out


def describe(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Headline statements derived from the monthly series."""
    if not rows:
        return {}
    latest = rows[-1]
    annual = rolling_totals(rows, 12)
    wet = max(rows, key=lambda r: r["precip_mm"])
    dry = min(rows, key=lambda r: r["precip_mm"])
    return {
        "suspect_months": [r["month"] for r in rows if r.get("suspect")],
        "recent_3m": rows[-3:],
        "latest_month": latest["month"],
        "latest_precip_mm": latest["precip_mm"],
        "latest_anomaly_pct": latest["anomaly_pct"],
        "driest_month": {"month": dry["month"], "precip_mm": dry["precip_mm"]},
        "wettest_month": {"month": wet["month"], "precip_mm": wet["precip_mm"]},
        "trailing_12m": annual[-1] if annual else None,
    }


def _assert_plausible(annual_mm: Optional[float], cells: int) -> None:
    """Refuse a total that no land surface on Earth produces.

    A unit error here is silent and severe: an off-by-1000 bug produced an annual
    "normal" of 0.8 mm for semi-arid rangeland, which reads as catastrophic drought
    and is absurd to anyone who knows the region. The driest inhabited places on
    Earth are near 50 mm/yr and the wettest near 12,000.
    """
    if annual_mm is None:
        return
    if not 20.0 <= annual_mm <= 12_000.0:
        raise ValueError(
            f"implausible annual precipitation of {annual_mm:.1f} mm; this is almost "
            "certainly a units or aggregation error, not a climate result"
        )


# --------------------------------------------------------------------------
# Series cache
# --------------------------------------------------------------------------

def cache_path(key: str, product: str = "rainfall") -> Path:
    """Where a series for this area and product lives.

    The area hash alone is not enough now that a second product provides the same
    measure: one key per area means ERA5 and CHIRPS for the same area collide, and
    whichever was written first is what a reader silently gets back. A reader
    choosing CHIRPS must never be served ERA5, so the product is part of the
    identity.

    The default product keeps the original filename, so an existing portfolio is
    still where it was rather than orphaned by a layout change nobody asked for.
    """
    if (product or "rainfall") == "rainfall":
        return cache_dir() / f"{key}.json"
    return cache_dir() / f"{key}-{product}.json"


def read_cache(key: str, product: str = "rainfall") -> Optional[dict]:
    path = cache_path(key, product)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("processing_version") != RAINFALL_PROCESSING_VERSION:
        return None
    return payload


def write_cache(key: str, payload: dict, product: str = "rainfall") -> None:
    path = cache_path(key, product)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=1, sort_keys=True))
    temporary.replace(path)


# --------------------------------------------------------------------------
# Public entry points
# --------------------------------------------------------------------------

RAINFALL_SOURCES = ("chirps",)


def reader_for(product_key: str):
    """The reader for a named product, or a refusal naming those that exist.

    Resolved lazily because the CHIRPS reader is defined further down, and a
    table built at import time would have to be ordered against the file.
    """

    key = (product_key or "rainfall").strip().lower()
    if key == "rainfall":
        return None                      # the ERA5 default, handled in read_cell_monthly
    if key not in RAINFALL_SOURCES:
        raise ValueError(
            f"{product_key!r} is not a rainfall source; available: "
            + ", ".join(("rainfall",) + RAINFALL_SOURCES))
    if key == "chirps":
        return chirps_cell_monthly
    raise ValueError(f"{product_key!r} is not a rainfall source")


def _fallback_message(reason: str) -> str:
    messages = {
        "outside_domain": "Boundary extends outside CHIRPS v3's 60°N–60°S domain; ERA5 was used instead.",
        "no_intersecting_chirps_cells": "No CHIRPS v3 land cells intersect this boundary; ERA5 was used instead.",
        "no_intersecting_chirps_land_cells": "No CHIRPS v3 land cells intersect this boundary; ERA5 was used instead.",
        "no_chirps_data_for_window": "CHIRPS v3 has no complete month in this window; ERA5 was used instead.",
        "chirps_source_unavailable": "CHIRPS v3 was unavailable, so ERA5 was used instead.",
        "chirps_catalog_unavailable": "The CHIRPS v3 catalog was unavailable, so ERA5 was used instead.",
        "chirps_catalog_missing_asset": "The CHIRPS v3 catalog did not expose a readable store; ERA5 was used instead.",
        "chirps_catalog_unsupported_asset": "The CHIRPS v3 catalog did not expose a readable store; ERA5 was used instead.",
    }
    return messages.get(reason, "CHIRPS v3 could not answer this request, so ERA5 was used instead.")


def _product_metadata(product: str) -> dict:
    if product == "chirps":
        return {
            "source": CHIRPS_SOURCE,
            "version": CHIRPS_VERSION,
            "doi": CHIRPS_DOI,
            "citation": CHIRPS_ATTRIBUTION,
            "attribution": CHIRPS_ATTRIBUTION,
            "license": CHIRPS_LICENSE,
            "licence": CHIRPS_LICENSE,
            "license_url": CHIRPS_LICENSE_URL,
            "resolution_degrees": CHIRPS_NATIVE_GRID_DEGREES,
            "resolution_km": round(CHIRPS_NATIVE_GRID_DEGREES * 111.32, 1),
            "reference_period": dict(CHIRPS_REFERENCE_PERIOD),
        }
    return {
        "source": ERA5_SOURCE,
        "version": ERA5_VERSION,
        "doi": ERA5_DOI,
        "citation": ERA5_CITATION,
        "attribution": ERA5_ATTRIBUTION,
        "license": ERA5_LICENSE,
        "licence": ERA5_LICENSE,
        "license_url": ERA5_LICENSE_URL,
        "resolution_degrees": ERA5_GRID_DEGREES,
        "resolution_km": round(ERA5_GRID_DEGREES * 111.32, 1),
        "reference_period": dict(ERA5_REFERENCE_PERIOD),
    }


def compute_series(
    geojson_geom: dict,
    *,
    start: str = "2015-01-01",
    end: Optional[str] = None,
    source=None,
    label: Optional[str] = None,
    product: Optional[str] = None,
) -> dict:
    """Compute the monthly series, climatology and anomaly for a study area.

    The expensive path, intended for offline precomputation.

    ``source`` may be a reader callable or the name of a product in the registry.
    CHIRPS v3 is the default product. When CHIRPS cannot answer -- outside 60N-60S,
    no intersecting land cells, no complete month in the window, or the store is
    unavailable -- the series is computed from ERA5 instead, labelled
    ``product: "rainfall"`` with ``requested_product: "chirps"`` and a ``fallback``
    record explaining why. It never silently returns empty data.
    """
    import numpy as np

    named = (product or "").strip().lower()
    if isinstance(source, str):
        named = named or source.strip().lower()
        source = reader_for(source)
    geom = shape(geojson_geom)
    if geom.is_empty or geom.geom_type not in {"Polygon", "MultiPolygon"}:
        raise ValueError("study area must be a non-empty polygon")
    minx, miny, maxx, maxy = geom.bounds
    bbox = [float(minx), float(miny), float(maxx), float(maxy)]
    end = end or datetime.date.today().replace(day=1).isoformat()

    if not named:
        if source is None or source is chirps_cell_monthly or getattr(source, "__name__", "") == "chirps_cell_monthly":
            named = "chirps"
        else:
            named = "rainfall"
    requested_product = named
    if requested_product not in ("chirps", "rainfall"):
        raise ValueError(
            f"{product!r} is not a rainfall product; choose 'chirps' or 'rainfall'"
        )

    window_start = min(start, CLIMATOLOGY_START)
    window_end = max(end, CLIMATOLOGY_END)

    def read_era5(reader=None):
        era_grid = _grid(_dataset_handle(), bbox)
        if not era_grid["longitudes"] or not era_grid["latitudes"]:
            raise ValueError("study area does not intersect the ERA5 grid")
        labels, matrix, coverage = read_cell_monthly(
            era_grid, window_start, window_end, reader, product="rainfall"
        )
        return era_grid, labels, matrix, coverage

    fallback = None
    effective_product = requested_product
    if requested_product == "chirps":
        reader = source if source is not None else chirps_cell_monthly
        grid = None
        union_labels = union_matrix = union_coverage = None
        if not in_chirps_domain(bbox):
            fallback = {
                "from": "chirps", "to": "rainfall", "reason": "outside_domain",
                "message": _fallback_message("outside_domain"),
            }
        else:
            try:
                grid = chirps_grid(geojson_geom)
                union_labels, union_matrix, union_coverage = read_cell_monthly(
                    grid, window_start, window_end, reader, product="chirps"
                )
                recent_positions = [
                    index for index, month in enumerate(union_labels)
                    if start[:7] <= month[:7] <= end[:7]
                ]
                if (not recent_positions
                        or not np.isfinite(union_matrix[recent_positions]).any()):
                    if reader is chirps_cell_monthly:
                        raise ChirpsUnavailable(
                            "no_chirps_data_for_window",
                            "CHIRPS v3 has no readable month in this window.",
                        )
                    raise ValueError("no rainfall data available for the requested period")
            except ChirpsUnavailable as exc:
                fallback = {
                    "from": "chirps", "to": "rainfall", "reason": exc.reason,
                    "message": _fallback_message(exc.reason),
                }
                grid = None
                union_labels = union_matrix = union_coverage = None
        if fallback is not None:
            effective_product = "rainfall"
            grid, union_labels, union_matrix, union_coverage = read_era5()
            union_coverage = dict(union_coverage)
            union_coverage["fallback"] = fallback
    else:
        grid, union_labels, union_matrix, union_coverage = read_era5(
            source if callable(source) and source is not chirps_cell_monthly else None
        )

    if not union_labels:
        raise ValueError("no rainfall data available for the requested period")

    def window_slice(first: str, last: str):
        # Compare year-month on both sides. Comparing the full start date against
        # a "YYYY-MM" key (`first <= label[:7]`) drops the window's first month,
        # because "2024-01-01" sorts after "2024-01" -- a longer string is greater
        # than its own prefix. Every window then silently lost its opening month,
        # which is the window being ignored rather than honoured.
        keep = [i for i, label in enumerate(union_labels)
                if first[:7] <= label[:7] <= last[:7]]
        if not keep:
            return [], np.empty((0, len(grid["latitudes"]),
                                 len(grid["longitudes"]))), dict(union_coverage)
        rows = union_matrix[keep]
        chosen = [union_labels[i] for i in keep]
        # The union read spans years, so its coverage lists every unreadable month
        # in that span. Each window has to see only its own, or a series would
        # claim to be missing months from a period it never covers.
        in_window = {label for label in chosen}
        coverage = dict(union_coverage)
        coverage["unreadable_months"] = sorted(
            (label for label in (union_coverage.get("unreadable_months") or [])
             if label in in_window)
        )
        coverage["preliminary_months"] = sorted(
            (label for label in (union_coverage.get("preliminary_months") or [])
             if label in in_window)
        )
        incomplete = union_coverage.get("incomplete_months") or {}
        coverage["incomplete_months"] = {
            label: detail for label, detail in incomplete.items() if label in in_window
        }
        coverage["months"] = len(chosen)
        return chosen, rows, coverage

    recent_labels, recent_matrix, recent_coverage = window_slice(start, end)
    base_labels, base_matrix, base_coverage = window_slice(
        CLIMATOLOGY_START, CLIMATOLOGY_END)
    if not recent_labels:
        raise ValueError("no rainfall data available for the requested period")

    # Average the cells belonging to this study area, weighting by cell area
    # (cos latitude) and skipping NaN cells. The matrix is (month, lat, lon).
    lat_weights = np.asarray(
        [max(0.0, math.cos(math.radians(float(lat)))) for lat in grid["latitudes"]],
        dtype="float64",
    )

    def area_mean(matrix) -> list[float]:
        out = []
        for block in matrix:
            finite = np.isfinite(block)
            if not finite.any():
                out.append(float("nan"))
                continue
            weights = lat_weights[:, None] * finite
            total_weight = float(weights.sum())
            if total_weight <= 0:
                out.append(float("nan"))
                continue
            out.append(float(np.nansum(block * weights) / total_weight))
        return out

    recent = dict(zip(recent_labels, area_mean(recent_matrix)))
    baseline = dict(zip(base_labels, area_mean(base_matrix)))

    preliminary_months = list(recent_coverage.get("preliminary_months") or [])
    prelim_set = set(preliminary_months)
    baseline_prelim = prelim_set | set(base_coverage.get("preliminary_months") or [])

    # Months the archive does not have must not enter the normal: one NaN makes
    # the annual mean NaN. Preliminary months are never part of the normal.
    baseline = {
        k: v for k, v in baseline.items()
        if math.isfinite(v) and k not in baseline_prelim
    }
    climatology = monthly_climatology(baseline, CLIMATOLOGY_START, CLIMATOLOGY_END)
    unreadable_recent = sorted(set(
        [k for k, v in recent.items() if not math.isfinite(v)]
        + [m for m in (recent_coverage.get("unreadable_months") or [])
           if start[:7] <= m[:7] <= end[:7]]
    ))
    incomplete_recent = {
        k: v for k, v in (recent_coverage.get("incomplete_months") or {}).items()
        if start[:7] <= k[:7] <= end[:7]
    }
    rows = anomalies(recent, climatology)
    if not rows:
        raise ValueError("no rainfall data available for the requested period")
    if effective_product == "chirps":
        for row in rows:
            row["data_status"] = "preliminary" if row["month"] in prelim_set else "final"

    cells = grid.get("cell_count") or (len(grid["longitudes"]) * len(grid["latitudes"]))
    annual_normal = sum(climatology.values()) if climatology else None
    _assert_plausible(annual_normal, cells)

    metadata = _product_metadata(effective_product)
    payload = {
        "processing_version": RAINFALL_PROCESSING_VERSION,
        "indicator": "monthly_precipitation",
        # A notification has to be able to name the area it is about, and the
        # geometry is deliberately not stored, so the label travels with the series.
        "label": label,
        **metadata,
        "retrieved": datetime.datetime.now(datetime.UTC).date().isoformat(),
        "bbox": bbox,
        "product": effective_product,
        "requested_product": requested_product,
        "grid_cells": cells,
        # Months the archive does not have, excluded rather than filled. A series
        # shorter than the window asked for is otherwise indistinguishable from a
        # series for a shorter period, which is a different claim entirely.
        "unreadable_months": unreadable_recent,
        "incomplete_months": incomplete_recent,
        "preliminary_months": preliminary_months,
        "final_through": union_coverage.get("final_through"),
        "preliminary_through": union_coverage.get("preliminary_through"),
        "climatology": {
            "start": CLIMATOLOGY_START,
            "end": CLIMATOLOGY_END,
            "standard": "WMO 1991-2020 normal",
            "monthly_mean_mm": {k: round(v, 1) for k, v in climatology.items()},
            "annual_mean_mm": round(annual_normal, 1) if annual_normal else None,
            "source": "CHIRPS v3.0 final" if effective_product == "chirps" else "ERA5",
        },
        "coverage": {"window": recent_coverage, "climatology": base_coverage},
        "series": rows,
        "summary": describe(rows),
        "window": {"start": start, "end": end},
    }
    if fallback is not None:
        payload["fallback"] = fallback
    return payload


def build_and_cache(
    geojson_geom: dict,
    *,
    start: str = "2015-01-01",
    source=None,
    upload: bool = False,
    label: Optional[str] = None,
    product: Optional[str] = None,
    **kwargs,
) -> dict:
    """Compute and store a series, returning the cached payload.

    With ``upload`` the series is also published, so the portfolio becomes a
    published artefact rather than local state tied to one machine.

    The flag is named ``upload``, not ``publish``: a parameter called ``publish``
    shadows the module-level ``publish()`` and turns the upload into a call on a
    bool, which only fails on the upload path.
    """
    key = geometry_hash(geojson_geom)
    # The product can arrive three ways: named, as a reader callable, or not at
    # all. CHIRPS v3 is the default; a callable carries no name, so it is treated
    # as ERA5 unless it is the CHIRPS reader rather than guessed at.
    named = (product or "").strip().lower()
    if not named and isinstance(source, str):
        named = source.strip().lower()
    if not named:
        named = "chirps" if (source is None or source is chirps_cell_monthly
                             or getattr(source, "__name__", "") == "chirps_cell_monthly") else "rainfall"
    product = named
    if product != "rainfall" and not isinstance(source, str) and source is None:
        # The product was named and no reader came with it, so the reader is
        # looked up from the name.
        source = reader_for(product)
    payload = compute_series(geojson_geom, start=start, source=source, label=label, product=product, **kwargs)
    payload["requested_product"] = payload.get("requested_product") or product
    if not payload.get("product"):
        payload["product"] = product
    write_cache(key, payload, product)
    if upload:
        publish(key, product)
    return payload


def _window_covers(payload: dict, window_start: Optional[str],
                   window_end: Optional[str]) -> bool:
    """Whether a stored payload already spans the requested window.

    The stored payload records the window it was computed for in
    ``payload["window"]``. Without this check, a narrower first window is
    served for any later, wider window: slicing a 12-month series with a
    60-month window still returns 12 rows, and ``describe`` then summarises
    only them. The fix must not let the stored series answer for a window it
    does not cover.
    """
    if not window_start and not window_end:
        return True
    stored = payload.get("window") or {}
    have_start = (stored.get("start") or "")[:10]
    have_end = (stored.get("end") or "")[:10]
    # Compare on YYYY-MM months; the series is monthly, so a request is covered
    # if its months are inside the stored months.
    want_start = (window_start or have_start or "")[:7]
    want_end = (window_end or have_end or "")[:7]
    if not want_start and not want_end:
        return True
    if not have_start or not have_end:
        # No recorded window (precomputed portfolio payloads predate this
        # field): fall back to the months actually present in the series.
        months = [r.get("month", "")[:7] for r in (payload.get("series") or [])
                  if r.get("month")]
        if not months:
            return False
        return (not want_start or min(months) <= want_start) \
            and (not want_end or max(months) >= want_end)
    return (not want_start or have_start[:7] <= want_start) \
        and (not want_end or have_end[:7] >= want_end)


def _window_precomputed_payload(payload: dict, window_start: Optional[str],
                                window_end: Optional[str]) -> dict:
    """Narrow a stored payload to the window the caller actually asked for.

    The stored series is the union of the request window and the 1991-2020
    climatology, so it can be far longer than the window a given call cares
    about. The served series is narrowend here rather than left for the browser
    to slice, so "what was requested" is also "what is served" -- for the monthly
    series, its summary, the coverage it reports and the window it names. The
    climatology is a fixed reference and is returned whole; it is not part of the
    window and slicing it would change the anomaly's basis.
    """
    if not window_start and not window_end:
        return payload
    start = (window_start or "")[:10]
    end = (window_end or "")[:10]

    def keep(month: str) -> bool:
        return (not start or month >= start) and (not end or month <= end)

    series = payload.get("series") or []
    windowed = [row for row in series if keep(row.get("month", ""))]
    clipped = dict(payload)
    clipped["series"] = windowed
    clipped["summary"] = describe(windowed) if windowed else {}
    clipped["window"] = {"start": window_start or (payload.get("window") or {}).get("start"),
                         "end": window_end or (payload.get("window") or {}).get("end")}
    clipped["unreadable_months"] = sorted(
        m for m in (payload.get("unreadable_months") or []) if keep(m))
    clipped["preliminary_months"] = sorted(
        m for m in (payload.get("preliminary_months") or []) if keep(m))
    clipped["incomplete_months"] = {
        m: detail for m, detail in (payload.get("incomplete_months") or {}).items() if keep(m)
    }
    coverage = dict(payload.get("coverage") or {})
    win_cov = dict(coverage.get("window") or {})
    if win_cov:
        win_cov["months"] = len(windowed)
        win_cov["unreadable_months"] = sorted(
            m for m in (win_cov.get("unreadable_months") or []) if keep(m))
        win_cov["preliminary_months"] = sorted(
            m for m in (win_cov.get("preliminary_months") or []) if keep(m))
        win_cov["incomplete_months"] = {
            m: detail for m, detail in (win_cov.get("incomplete_months") or {}).items() if keep(m)
        }
        coverage["window"] = win_cov
        clipped["coverage"] = coverage
    return clipped


def cached_context_by_key(key: str, product: str = "rainfall", *,
                          window_start: Optional[str] = None,
                          window_end: Optional[str] = None) -> dict:
    """Result for a caller that already knows the key.

    Keeps the same miss contract as :func:`cached_context`, without asking for a
    polygon that can be a megabyte of coordinates.
    """
    payload = read_cache(key, product) or fetch(key, product=product)
    # A stored payload that does not span the requested window must not answer
    # for it: slicing a narrower series with a wider window silently returns
    # the narrower one. Report it as not computed so the caller queues a wider
    # read instead of showing the old window under the new label.
    if payload is not None and not _window_covers(payload, window_start, window_end):
        payload = None
    if payload is None:
        source_name = "CHIRPS v3.0" if product == "chirps" else "ERA5"
        return {
            "status": "not_computed",
            "product": product,
            "indicator": "monthly_precipitation",
            "reason": "no_precomputed_series",
            "message": (
                f"No {source_name} precipitation series has been computed for this "
                "study area yet. It will appear here when the requested reading is complete."
            ),
            "cache_key": key,
        }
    # The key is the caller's handle on this area: it is what /rainfall/status
    # polls and what /rainfall/forget needs in order to remove it. It used to be
    # returned only on a *miss*, so the key reached the browser only when there
    # was nothing stored -- which is precisely when there is nothing to delete.
    result = {"status": "ok", "cache_key": key, **payload}
    return _window_precomputed_payload(result, window_start, window_end)


def cached_context(geojson_geom: dict, product: str = "rainfall", *,
                   window_start: Optional[str] = None,
                   window_end: Optional[str] = None) -> dict:
    """Result for the request path: a cached series, or an explicit miss.

    The request path never computes. A local hit is served without any network
    call; a miss falls back to the remote once and, if found, caches it locally so
    the next request is a plain file read again.
    """
    key = geometry_hash(geojson_geom)
    # A reader asking for a product must be served that product's cache, not the
    # area's other one.
    payload = read_cache(key, product) or fetch(key, product=product)
    # A stored payload that does not span the requested window must not answer
    # for it: slicing a narrower series with a wider window silently returns
    # the narrower one. Report it as not computed so the caller queues a wider
    # read instead of showing the old window under the new label.
    if payload is not None and not _window_covers(payload, window_start, window_end):
        payload = None
    if payload is None:
        source_name = "CHIRPS v3.0" if product == "chirps" else "ERA5"
        return {
            "status": "not_computed",
            "product": product,
            "indicator": "monthly_precipitation",
            "reason": "no_precomputed_series",
            "message": (
                f"{source_name} precipitation for this exact study area has not been "
                "computed yet. It will appear here when the requested reading is complete."
            ),
            "cache_key": key,
        }
    # The key is the caller's handle on this area: it is what /rainfall/status
    # polls and what /rainfall/forget needs in order to remove it. It used to be
    # returned only on a *miss*, so the key reached the browser only when there
    # was nothing stored -- which is precisely when there is nothing to delete.
    result = {"status": "ok", "cache_key": key, **payload}
    return _window_precomputed_payload(result, window_start, window_end)


# ------------------------------------------------------------ CHIRPS v3.0
#
# CHIRPS version 3.0 is a daily, 0.05 degree (~5.6 km) satellite-and-gauge
# precipitation product from the UCSB Climate Hazards Center, published as an
# analysis-ready Icechunk store by dynamical.org from the Climate Hazards Center
# archive. It is the default rainfall product for land within 60N-60S. ERA5 stays
# as the explicit alternative and as the automatic fallback outside that domain.
#
# Daily rates (kg m-2 s-1, equivalent to mm/s) are aggregated to the monthly
# totals this product has always served: a month is included only when every
# calendar day is present and at least one study-area cell is finite, so a
# missing day or month is reported rather than filled. The 1991-2020 normal is
# computed from final data only. Preliminary months are used only after the
# latest final month and are flagged, never silently mixed in.

CHIRPS_VERSION = "3.0"
CHIRPS_NATIVE_GRID_DEGREES = 0.05
CHIRPS_DOMAIN_NORTH = 60.0
CHIRPS_DOMAIN_SOUTH = -60.0
CHIRPS_DAILY_TO_MM = 86400.0
CHIRPS_VARIABLE = "precipitation_surface"
CHIRPS_STAC_FINAL_URL = "https://stac.dynamical.org/ucsb-chc-chirps-analysis-final/collection.json"
CHIRPS_STAC_PRELIMINARY_URL = "https://stac.dynamical.org/ucsb-chc-chirps-analysis-preliminary/collection.json"
CHIRPS_SOURCE = "CHIRPS v3.0 (UCSB Climate Hazards Center, 0.05° daily, via dynamical.org)"
CHIRPS_DOI = "10.15780/G2JQ0P"
CHIRPS_LICENSE = "CC-BY-4.0"
CHIRPS_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
CHIRPS_ATTRIBUTION = (
    "UCSB Climate Hazards Center CHIRPS version 3.0 data processed by dynamical.org "
    "from the Climate Hazards Center data archive. Funk, C., Peterson, P., Harrison, L. et al. "
    "The Climate Hazards Center Infrared Precipitation with Stations, Version 3. "
    "Sci Data 13, 718 (2026), data https://doi.org/10.15780/G2JQ0P."
)
CHIRPS_REFERENCE_PERIOD = {
    "start": CLIMATOLOGY_START,
    "end": CLIMATOLOGY_END,
    "standard": "WMO 1991-2020 normal",
}
CHIRPS_LATENCY_DAYS = "1-30"

ERA5_VERSION = "ERA5 (Earthmover Icechunk edition, 0.25° hourly reanalysis)"
ERA5_LICENSE = "CC-BY-4.0"
ERA5_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
ERA5_ATTRIBUTION = ERA5_CITATION
ERA5_REFERENCE_PERIOD = {
    "start": CLIMATOLOGY_START,
    "end": CLIMATOLOGY_END,
    "standard": "WMO 1991-2020 normal",
}


class ChirpsUnavailable(RuntimeError):
    """CHIRPS v3 could not answer, so the caller should fall back to ERA5."""

    def __init__(self, reason: str, message: str = ""):
        super().__init__(message or reason)
        self.reason = reason


def _month_range(start: str, end: str) -> list[str]:
    """Month starts from start to end inclusive."""
    out, year, month = [], int(start[:4]), int(start[5:7])
    while f"{year:04d}-{month:02d}-01" <= end:
        out.append(f"{year:04d}-{month:02d}-01")
        month += 1
        if month == 13:
            month, year = 1, year + 1
    return out


def chirps_collection_url(kind: str = "final") -> str:
    if kind == "preliminary":
        return (os.getenv("CHIRPS_STAC_PRELIMINARY_URL") or CHIRPS_STAC_PRELIMINARY_URL).strip()
    return (os.getenv("CHIRPS_STAC_FINAL_URL") or CHIRPS_STAC_FINAL_URL).strip()


def _fetch_json(url: str, timeout: float = 25.0) -> dict:
    import urllib.request

    request = urllib.request.Request(
        url, headers={"User-Agent": "GeoContextualize/1.0 (+https://geocontextualize.tech)"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def chirps_icechunk_href(kind: str = "final") -> str:
    """Resolve the Icechunk store href from the STAC collection, never a version path."""
    try:
        collection = _fetch_json(chirps_collection_url(kind))
    except Exception as exc:  # noqa: BLE001 - network/catalog failures are a fallback reason
        raise ChirpsUnavailable(
            "chirps_catalog_unavailable",
            f"Could not read the CHIRPS v3 {kind} STAC collection: {type(exc).__name__}",
        ) from exc
    assets = collection.get("assets") or {}
    preferred = assets.get("icechunk-https") or {}
    href = preferred.get("href")
    if not href:
        legacy = assets.get("icechunk") or {}
        href = (((legacy.get("alternate") or {}).get("https") or {}).get("href")
                or legacy.get("href"))
    if not href:
        raise ChirpsUnavailable(
            "chirps_catalog_missing_asset",
            f"The CHIRPS v3 {kind} STAC collection has no icechunk-https asset.",
        )
    if not str(href).startswith(("http://", "https://")):
        raise ChirpsUnavailable(
            "chirps_catalog_unsupported_asset",
            "The CHIRPS v3 catalog only exposed an asset this reader cannot open anonymously.",
        )
    return str(href)


_CHIRPS_LOCK = threading.Lock()
_CHIRPS_HANDLES: dict[str, Any] = {}


def _open_chirps_dataset(kind: str = "final"):
    href = chirps_icechunk_href(kind)
    with _CHIRPS_LOCK:
        cached = _CHIRPS_HANDLES.get(href)
        if cached is not None:
            return cached
    try:
        import icechunk
        import xarray as xr

        storage = icechunk.http_storage(href)
        repo = icechunk.Repository.open(storage)
        session = repo.readonly_session("main")
        dataset = xr.open_zarr(session.store, consolidated=False)
    except Exception as exc:  # noqa: BLE001 - store failures trigger the ERA5 fallback
        raise ChirpsUnavailable(
            "chirps_source_unavailable",
            f"Could not open the CHIRPS v3 {kind} store: {type(exc).__name__}",
        ) from exc
    with _CHIRPS_LOCK:
        _CHIRPS_HANDLES[href] = dataset
    return dataset


def in_chirps_domain(bbox: list[float]) -> bool:
    south = min(bbox[1], bbox[3])
    north = max(bbox[1], bbox[3])
    return south >= CHIRPS_DOMAIN_SOUTH and north <= CHIRPS_DOMAIN_NORTH


def _chirps_grid_cache_key(grid: dict) -> str:
    mask = grid.get("intersects")
    digest = ""
    if mask is not None:
        import hashlib as _hashlib

        import numpy as _np

        digest = _hashlib.sha256(_np.asarray(mask, dtype="uint8").tobytes()).hexdigest()[:16]
    return digest


def chirps_grid(geojson_geom: dict) -> dict:
    """CHIRPS v3 0.05 degree cells intersecting the study polygon.

    The returned grid is rectangular (unique latitudes x unique longitudes) with an
    ``intersects`` mask so only cells touching the polygon contribute to the area
    mean. A boundary with no intersecting cells raises ``ChirpsUnavailable`` so
    the caller falls back to ERA5 rather than returning an empty series.
    """
    import numpy as np
    from shapely import box as shapely_box
    from shapely import intersects as shapely_intersects

    geom = shape(geojson_geom)
    if geom.is_empty or geom.geom_type not in {"Polygon", "MultiPolygon"}:
        raise ValueError("study area must be a non-empty polygon")
    minx, miny, maxx, maxy = geom.bounds
    if not in_chirps_domain([minx, miny, maxx, maxy]):
        raise ChirpsUnavailable(
            "outside_domain",
            "Boundary extends outside CHIRPS v3's 60°N–60°S domain.",
        )
    step = CHIRPS_NATIVE_GRID_DEGREES
    half = step / 2.0
    # The archive's cell centres: latitude 59.975 down to -59.975, longitude
    # -179.975 to 179.975 (a half-step inside the cell edges).
    lat_top = CHIRPS_DOMAIN_NORTH - half
    lon_left = -180.0 + half
    k0 = max(0, int(math.floor((lat_top - maxy) / step)) - 1)
    k1 = min(2399, int(math.ceil((lat_top - miny) / step)) + 1)
    i0 = max(0, int(math.floor((minx - lon_left) / step)) - 1)
    i1 = min(7199, int(math.ceil((maxx - lon_left) / step)) + 1)
    lats = [round(lat_top - k * step, 6) for k in range(k0, k1 + 1)]
    lons = [round(lon_left + i * step, 6) for i in range(i0, i1 + 1)]
    if not lats or not lons:
        raise ChirpsUnavailable("no_intersecting_chirps_cells", "No CHIRPS v3 cells intersect this boundary.")
    lon2d, lat2d = np.meshgrid(np.asarray(lons), np.asarray(lats))
    cells = shapely_box(lon2d - half, lat2d - half, lon2d + half, lat2d + half)
    mask = np.asarray(shapely_intersects(cells, geom), dtype=bool)
    if not mask.any():
        raise ChirpsUnavailable("no_intersecting_chirps_cells", "No CHIRPS v3 cells intersect this boundary.")
    return {
        "latitudes": lats,
        "longitudes": lons,
        "intersects": mask.tolist(),
        "cell_count": int(mask.sum()),
        "cell_degrees": step,
    }


def _dates_of(dataset) -> "list[str]":
    import numpy as np

    times = np.asarray(dataset["time"].values, dtype="datetime64[D]")
    return times.astype(str).tolist()


def _complete_months_of(dataset) -> list[str]:
    """Months for which the dataset holds every calendar day."""
    import calendar

    days = set(_dates_of(dataset))
    if not days:
        return []
    first, last = min(days)[:7], max(days)[:7]
    complete = []
    for label in _month_range(first + "-01", last + "-01"):
        year, month = int(label[:4]), int(label[5:7])
        ndays = calendar.monthrange(year, month)[1]
        if all(f"{year:04d}-{month:02d}-{day:02d}" in days for day in range(1, ndays + 1)):
            complete.append(label)
    return complete


def monthly_totals_from_daily(times, values, expected_months: list[str]):
    """Sum daily mm values into monthly totals, honestly.

    ``values`` has shape (day, latitude, longitude). A cell-month is kept only when
    every calendar day of that month is present in the time axis and finite for
    that cell; otherwise it is NaN and the month is reported in ``dropped``. No
    partial month is scaled or filled.
    """
    import calendar

    import numpy as np

    day_index = {}
    for position, day in enumerate(np.asarray(times, dtype="datetime64[D]").astype(str)):
        day_index[str(day)] = position
    out = np.full((len(expected_months), values.shape[1], values.shape[2]), np.nan, dtype="float32")
    dropped: dict[str, dict] = {}
    for row, label in enumerate(expected_months):
        year, month = int(label[:4]), int(label[5:7])
        ndays = calendar.monthrange(year, month)[1]
        positions = []
        missing_days = []
        for day in range(1, ndays + 1):
            key = f"{year:04d}-{month:02d}-{day:02d}"
            pos = day_index.get(key)
            if pos is None:
                missing_days.append(key)
            else:
                positions.append(pos)
        if missing_days:
            dropped[label] = {
                "reason": "missing_days",
                "missing_day_count": len(missing_days),
                "missing_days": missing_days[:5],
            }
            continue
        block = values[positions]
        complete_cell = np.isfinite(block).all(axis=0)
        if not complete_cell.any():
            reason = "no_finite_cells" if not np.isfinite(block).any() else "partial_daily_coverage"
            dropped[label] = {"reason": reason}
            continue
        total = np.where(complete_cell, np.nansum(block, axis=0), np.nan)
        out[row] = total.astype("float32")
    return out, dropped


def _select_chirps_daily(dataset, grid: dict, first_label: str, last_label: str):
    import calendar

    import numpy as np

    last_year, last_month = int(last_label[:4]), int(last_label[5:7])
    last_day = calendar.monthrange(last_year, last_month)[1]
    lats = grid["latitudes"]
    lons = grid["longitudes"]
    selection = (
        dataset[CHIRPS_VARIABLE]
        .sel(
            latitude=slice(max(lats), min(lats)),
            longitude=slice(min(lons), max(lons)),
            time=slice(first_label[:7] + "-01",
                       f"{last_year:04d}-{last_month:02d}-{last_day:02d}"),
        )
        .reindex(latitude=lats, longitude=lons, method="nearest", tolerance=0.001)
    )
    values = np.asarray(selection.values, dtype="float32") * CHIRPS_DAILY_TO_MM
    mask = grid.get("intersects")
    if mask is not None:
        mask_array = np.asarray(mask, dtype=bool)
        if mask_array.shape == values.shape[1:]:
            values[:, ~mask_array] = np.nan
    return np.asarray(selection.time.values, dtype="datetime64[D]"), values


def _fill_months_from_dataset(dataset, grid: dict, months: list[str], out, labels: list[str],
                              dropped: dict, kind: str) -> bool:
    """Read ``months`` from one dataset into ``out``; returns whether any cell was finite."""
    import numpy as np

    if not months:
        return False
    first_label, last_label = min(months), max(months)
    try:
        times, values = _select_chirps_daily(dataset, grid, first_label, last_label)
    except ChirpsUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - a store read failure falls back to ERA5
        raise ChirpsUnavailable(
            "chirps_source_unavailable",
            f"Could not read CHIRPS v3 {kind} data: {type(exc).__name__}",
        ) from exc
    if values.ndim != 3 or values.shape[1] != len(grid["latitudes"]) or values.shape[2] != len(grid["longitudes"]):
        raise ChirpsUnavailable(
            "chirps_source_unavailable",
            "The CHIRPS v3 store returned an unexpected grid shape.",
        )
    finite = bool(np.isfinite(values).any())
    block, block_dropped = monthly_totals_from_daily(times, values, months)
    for label, detail in block_dropped.items():
        dropped[label] = {"reason": detail.get("reason", "missing_days"), "source": kind, **detail}
    for offset, label in enumerate(months):
        if label in labels:
            out[labels.index(label)] = block[offset]
    return finite


def chirps_cell_monthly(grid: dict, start: str, end: str):
    """Monthly CHIRPS v3 totals per cell, with final/preliminary provenance.

    Final data answer completed months. Months after the latest complete final
    month are read from the preliminary product only when that product also has a
    complete month, and every such month is named in ``preliminary_months``.
    """
    import numpy as np

    labels = _month_range(start, end)
    nlat, nlon = len(grid["latitudes"]), len(grid["longitudes"])
    matrix = np.full((len(labels), nlat, nlon), np.nan, dtype="float32")
    if not labels:
        return labels, matrix, {
            "source": "chirps-v3.0",
            "months": 0,
            "unreadable_months": [],
            "preliminary_months": [],
            "incomplete_months": {},
        }

    final_ds = _open_chirps_dataset("final")
    final_months = _complete_months_of(final_ds)
    if not final_months:
        raise ChirpsUnavailable("chirps_source_unavailable", "CHIRPS v3 final data has no complete month.")
    latest_final = max(final_months)
    final_set = set(final_months)

    wanted_final = [label for label in labels if label in final_set]
    wanted_after_final = [label for label in labels if label > latest_final]
    prelim_set: set[str] = set()
    prelim_ds = None
    prelim_available = False
    prelim_latest = None
    if wanted_after_final:
        try:
            prelim_ds = _open_chirps_dataset("preliminary")
            prelim_months = _complete_months_of(prelim_ds)
            prelim_set = {label for label in wanted_after_final if label in set(prelim_months)}
            prelim_available = True
            prelim_latest = max(prelim_months) if prelim_months else None
        except ChirpsUnavailable:
            prelim_available = False

    dropped: dict[str, dict] = {}
    any_finite = False
    if wanted_final:
        any_finite = _fill_months_from_dataset(
            final_ds, grid, wanted_final, matrix, labels, dropped, "final"
        ) or any_finite
    if prelim_set and prelim_ds is not None:
        any_finite = _fill_months_from_dataset(
            prelim_ds, grid, sorted(prelim_set), matrix, labels, dropped, "preliminary"
        ) or any_finite

    for label in labels:
        if label not in final_set and label not in prelim_set:
            if label > latest_final:
                dropped.setdefault(label, {
                    "reason": "preliminary_incomplete_or_unavailable",
                    "source": "preliminary",
                })
            else:
                dropped.setdefault(label, {"reason": "missing_from_final", "source": "final"})
        elif label in labels:
            row = labels.index(label)
            if not np.isfinite(matrix[row]).any():
                dropped.setdefault(label, {
                    "reason": "missing_days" if label not in dropped else dropped[label].get("reason", "missing_days"),
                    "source": "preliminary" if label in prelim_set else "final",
                })
    unreadable = sorted(dropped)
    if not any_finite:
        raise ChirpsUnavailable(
            "no_intersecting_chirps_land_cells",
            "The boundary intersects CHIRPS v3 cells, but none contains land data in the requested period.",
        )
    coverage = {
        "source": "chirps-v3.0",
        "months": len(labels),
        "unreadable_months": unreadable,
        "preliminary_months": sorted(prelim_set),
        "final_through": latest_final,
        "preliminary_through": prelim_latest,
        "preliminary_available": prelim_available,
        "incomplete_months": dropped,
        "monthly_rule": "All calendar days present for a cell; area mean over finite cells; no partial months.",
    }
    return labels, matrix, coverage
