"""Place Context: nearby amenities and road access from Overture Maps.

Overture Places and Transportation are cloud-native GeoParquet on public S3.
We query only the bounding box around the project with DuckDB (httpfs + spatial)
and compute counts, nearest features and distance bands in a local azimuthal
equidistant projection. Every result carries the release id, licence and the
limits of the source; nothing here is a score.

This module is part of the new ``app/`` structure and deliberately does not
import the legacy monolith.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
from collections import OrderedDict
from typing import Any

from pyproj import Transformer
from shapely.geometry import mapping, shape
from shapely.ops import transform as shapely_transform
from shapely.ops import unary_union

OVERTURE_RELEASE = os.environ.get("OVERTURE_RELEASE", "2026-12-16.0")
OVERTURE_S3 = "s3://overturemaps-us-west-2/release"
PLACES_URL = f"{OVERTURE_S3}/{OVERTURE_RELEASE}/theme=places/type=place/*"
ROADS_URL = f"{OVERTURE_S3}/{OVERTURE_RELEASE}/theme=transportation/type=segment/*"
PLACES_MIN_CONFIDENCE = 0.5
DEFAULT_BANDS_KM = (2, 5, 10)
ROAD_CLASSES = ("motorway", "trunk", "primary", "secondary", "tertiary")

GROUP_LABELS = {
    "education": "Education",
    "healthcare": "Healthcare",
    "retail": "Retail",
    "food_and_drink": "Food & drink",
    "recreation": "Recreation",
    "lodging": "Lodging",
    "transport": "Transport",
}

_CATEGORY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("healthcare", ("hospital", "clinic", "doctor", "dentist", "pharmacy", "medical")),
    ("education", ("school", "university", "college", "kindergarten", "library")),
    ("food_and_drink", ("restaurant", "cafe", "coffee", "bar", "fast_food", "bakery", "brewery", "pub")),
    ("retail", ("supermarket", "grocery", "shopping_mall", "department_store", "market", "store", "mall")),
    ("recreation", ("park", "golf", "sports", "gym", "fitness", "swimming", "museum", "cinema", "playground", "attraction", "zoo", "stadium")),
    ("lodging", ("hotel", "motel", "resort", "guest_house", "hostel")),
    ("transport", ("airport", "ferry", "bus_stop", "train_station", "transit", "taxi", "parking")),
)

_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_CACHE_LIMIT = 128


def _shape_from_geojson(geojson: dict) -> Any:
    if not isinstance(geojson, dict):
        raise ValueError("Boundary must be a GeoJSON object.")
    kind = geojson.get("type")
    if kind == "FeatureCollection":
        geoms = []
        for feature in geojson.get("features") or []:
            geom = (feature or {}).get("geometry")
            if geom:
                geoms.append(shape(geom))
        if not geoms:
            raise ValueError("Boundary contains no features.")
        return unary_union(geoms)
    if kind == "Feature":
        return shape(geojson["geometry"])
    return shape(geojson)


def _identify_group(basic_category: Any, taxonomy: Any) -> str | None:
    parts: list[str] = []
    if isinstance(taxonomy, str):
        try:
            taxonomy = json.loads(taxonomy)
        except Exception:
            taxonomy = None
    if isinstance(taxonomy, dict):
        for key in ("primary", "basic_category"):
            value = taxonomy.get(key)
            if value:
                parts.append(str(value))
        hierarchy = taxonomy.get("hierarchy")
        if isinstance(hierarchy, list):
            for item in hierarchy:
                if isinstance(item, list):
                    parts.extend(str(entry) for entry in item)
                elif item:
                    parts.append(str(item))
    if basic_category:
        parts.append(str(basic_category))
    haystack = " ".join(parts).lower().replace("-", "_")
    if not haystack:
        return None
    for group, needles in _CATEGORY_RULES:
        if any(needle in haystack for needle in needles):
            return group
    return None


def _local_transform(boundary: Any):
    centroid = boundary.centroid
    proj = (
        f"+proj=aeqd +lat_0={centroid.y} +lon_0={centroid.x} "
        "+datum=WGS84 +units=m +no_defs"
    )
    transformer = Transformer.from_crs("EPSG:4326", proj, always_xy=True)
    boundary_m = shapely_transform(transformer.transform, boundary)
    return transformer, boundary_m


def _band_counts(distances_m: list[float], bands_km: tuple[int, ...]) -> dict:
    return {
        str(band): sum(1 for d in distances_m if d <= band * 1000)
        for band in bands_km
    }


def _query_places(bbox: tuple[float, float, float, float]) -> list[dict]:
    import duckdb

    xmin, ymin, xmax, ymax = bbox
    con = duckdb.connect()
    try:
        con.execute("SET home_directory='/tmp'")
        con.execute("INSTALL spatial; LOAD spatial; INSTALL httpfs; LOAD httpfs;")
        con.execute("CREATE OR REPLACE SECRET overture (TYPE S3, PROVIDER CONFIG, KEY_ID '', SECRET '', REGION 'us-west-2')")
        sql = f"""
            SELECT
                names.primary AS name,
                basic_category,
                CAST(taxonomy AS JSON) AS taxonomy,
                confidence,
                ST_X(geometry) AS lon,
                ST_Y(geometry) AS lat
            FROM read_parquet('{PLACES_URL}')
            WHERE bbox.xmax >= ? AND bbox.xmin <= ?
              AND bbox.ymax >= ? AND bbox.ymin <= ?
              AND confidence IS NOT NULL
              AND confidence >= ?
        """
        rows = con.execute(sql, [xmin, xmax, ymin, ymax, PLACES_MIN_CONFIDENCE]).fetchall()
    finally:
        con.close()
    return [
        {
            "name": row[0],
            "basic_category": row[1],
            "taxonomy": row[2],
            "confidence": row[3],
            "lon": row[4],
            "lat": row[5],
        }
        for row in rows
        if row[4] is not None and row[5] is not None
    ]


def _query_roads(bbox: tuple[float, float, float, float]) -> list[dict]:
    import duckdb

    xmin, ymin, xmax, ymax = bbox
    con = duckdb.connect()
    try:
        con.execute("SET home_directory='/tmp'")
        con.execute("INSTALL spatial; LOAD spatial; INSTALL httpfs; LOAD httpfs;")
        con.execute("CREATE OR REPLACE SECRET overture (TYPE S3, PROVIDER CONFIG, KEY_ID '', SECRET '', REGION 'us-west-2')")
        sql = f"""
            SELECT class, ST_AsGeoJSON(geometry) AS geom
            FROM read_parquet('{ROADS_URL}')
            WHERE bbox.xmax >= ? AND bbox.xmin <= ?
              AND bbox.ymax >= ? AND bbox.ymin <= ?
              AND class IN ('motorway', 'trunk', 'primary', 'secondary', 'tertiary')
            LIMIT 10000
        """
        rows = con.execute(sql, [xmin, xmax, ymin, ymax]).fetchall()
    finally:
        con.close()
    return [
        {"class": row[0], "geometry": json.loads(row[1])}
        for row in rows
        if row[1]
    ]


def _aggregate(
    boundary: Any,
    places: list[dict],
    roads: list[dict],
    *,
    bands_km: tuple[int, ...],
) -> dict:
    transformer, boundary_m = _local_transform(boundary)

    grouped: dict[str, list[tuple[float, str | None]]] = {
        key: [] for key in GROUP_LABELS
    }
    for place in places:
        group = _identify_group(place.get("basic_category"), place.get("taxonomy"))
        if group is None:
            continue
        point = shape({"type": "Point", "coordinates": [place["lon"], place["lat"]]})
        point_m = shapely_transform(transformer.transform, point)
        distance_m = 0.0 if boundary_m.contains(point_m) else boundary_m.distance(point_m)
        grouped[group].append((distance_m, place.get("name")))

    groups: dict[str, dict] = {}
    for key, items in grouped.items():
        items.sort(key=lambda item: item[0])
        distances = [distance for distance, _ in items]
        groups[key] = {
            "label": GROUP_LABELS[key],
            "count": len(items),
            "within_boundary": sum(1 for d in distances if d == 0),
            "bands": _band_counts(distances, bands_km),
            "nearest": [
                {"name": name, "distance_km": round(distance / 1000, 2)}
                for distance, name in items[:3]
            ],
        }

    road_features = []
    for row in roads:
        try:
            geom = shape(row["geometry"])
        except Exception:
            continue
        geom_m = shapely_transform(transformer.transform, geom)
        distance_m = 0.0 if boundary_m.intersects(geom_m) else boundary_m.distance(geom_m)
        road_features.append((distance_m, row.get("class"), geom_m))

    road_features.sort(key=lambda item: item[0])
    nearest = road_features[0] if road_features else None
    access = {
        "nearest_major_road": (
            {
                "class": nearest[1],
                "distance_km": round(nearest[0] / 1000, 2),
            }
            if nearest else None
        ),
        "major_road_km_within_5km": round(
            sum(geom.length for d, _, geom in road_features if d <= 5000) / 1000, 1
        ),
        "major_road_km_within_10km": round(
            sum(geom.length for d, _, geom in road_features if d <= 10000) / 1000, 1
        ),
        "classes": sorted({cls for _, cls, _ in road_features if cls}),
    }
    return {"groups": groups, "access": access}


def place_context(
    geojson: dict,
    *,
    bands_km: tuple[int, ...] = DEFAULT_BANDS_KM,
    release: str = OVERTURE_RELEASE,
) -> dict:
    """Return mapped amenities and road access around one project boundary.

    The result is evidence, not a verdict: it says what is *mapped* in Overture
    Places at the given release, with provenance, confidence filtering and
    limits. A failed remote query returns ``available: false`` rather than an
    exception so a baseline reading can still be produced.
    """
    boundary = _shape_from_geojson(geojson)
    bands_km = tuple(sorted({int(b) for b in bands_km}))
    cache_key = hashlib.sha1(
        boundary.wkb + str((release, bands_km)).encode()
    ).hexdigest()
    if cache_key in _CACHE:
        cached = _CACHE.pop(cache_key)
        _CACHE[cache_key] = cached
        return cached

    max_band_m = max(bands_km) * 1000
    # A simple geographic expansion is enough for the query window; the exact
    # distance is computed later in the local projection.
    lat = boundary.centroid.y
    deg_lat = max_band_m / 111_320
    deg_lon = max_band_m / (111_320 * max(0.1, math.cos(math.radians(lat))))
    xmin, ymin, xmax, ymax = boundary.bounds
    bbox = (
        xmin - deg_lon,
        ymin - deg_lat,
        xmax + deg_lon,
        ymax + deg_lat,
    )

    try:
        places = _query_places(bbox)
        roads = _query_roads(bbox)
        aggregate = _aggregate(boundary, places, roads, bands_km=bands_km)
        status = "ok"
        error = None
    except Exception as exc:  # remote query must not take down a reading
        places = []
        roads = []
        aggregate = {
            "groups": {
                key: {
                    "label": label,
                    "count": 0,
                    "within_boundary": 0,
                    "bands": {str(b): 0 for b in bands_km},
                    "nearest": [],
                }
                for key, label in GROUP_LABELS.items()
            },
            "access": {
                "nearest_major_road": None,
                "major_road_km_within_5km": 0,
                "major_road_km_within_10km": 0,
                "classes": [],
            },
        }
        status = "unavailable"
        error = f"{type(exc).__name__}: {str(exc)[:180]}"

    result = {
        "status": status,
        "available": status == "ok",
        "source": {
            "name": "Overture Maps",
            "places": {
                "dataset": "Overture Places",
                "release": release,
                "licence": "CDLA-Permissive-2.0 / Apache-2.0",
                "attribution": "© Overture Maps Foundation",
                "minimum_confidence": PLACES_MIN_CONFIDENCE,
            },
            "transportation": {
                "dataset": "Overture Transportation",
                "release": release,
                "licence": "ODbL",
                "attribution": "© Overture Maps Foundation; © OpenStreetMap contributors",
            },
            "retrieved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        "method": "Overture Places & Transportation; distance from project boundary in local azimuthal equidistant projection",
        "bands_km": list(bands_km),
        "summary": aggregate,
        "limits": [
            "Amenity counts reflect places mapped in Overture, not every real amenity; coverage varies by area and category.",
            "Places below the confidence threshold are excluded; places may be duplicated or misclassified.",
            "Road access is measured to Overture road centrelines as a straight-line distance, not drive time.",
        ],
        "missing": [
            "Drive-time or public transport frequency",
            "Capacity, quality or affordability of amenities",
            "Planning, title and geo-technical suitability — refer to the relevant specialist",
        ],
        "error": error,
    }
    _CACHE[cache_key] = result
    while len(_CACHE) > _CACHE_LIMIT:
        _CACHE.popitem(last=False)
    return result
