"""Boundary file ingestion: GeoJSON, KML, KMZ and zipped shapefiles.

This is the beginning of the strangler refactor out of ``main.py``: new
functionality lands in small, single-purpose modules under ``app/`` while the
legacy monolith keeps working. ``convert_boundary_bytes`` returns a plain
GeoJSON object; ``canonicalize_geojson`` in ``main.py`` remains the single
validator and repairer for everything downstream.
"""

from __future__ import annotations

import glob
import json
import os
import tempfile
import zipfile
from typing import Any


class BoundaryConversionError(ValueError):
    """The uploaded file could not be read as one polygonal boundary."""


def _gdf_to_geojson(gdf: Any) -> dict:
    import shapely
    from shapely.geometry import mapping
    from shapely.ops import unary_union

    if gdf is None or len(gdf) == 0:
        raise BoundaryConversionError("The uploaded file contains no features.")
    if getattr(gdf, "crs", None) is not None:
        try:
            gdf = gdf.to_crs("EPSG:4326")
        except Exception:
            pass
    geoms = [g for g in gdf.geometry if g is not None and not g.is_empty]
    if not geoms:
        raise BoundaryConversionError("The uploaded file contains no geometries.")
    geom = unary_union(geoms)
    if geom.geom_type not in {"Polygon", "MultiPolygon"}:
        raise BoundaryConversionError(
            "The uploaded file must contain polygons, not points or lines."
        )
    return {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {}, "geometry": mapping(geom)}],
    }


def _find_one(root: str, pattern: str, label: str) -> str:
    matches = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    if not matches:
        raise BoundaryConversionError(f"The archive contains no {label}.")
    return matches[0]


def convert_boundary_bytes(data: bytes, filename: str) -> dict:
    """Convert an uploaded boundary file into a WGS84 GeoJSON FeatureCollection.

    Supported: .geojson/.json, .kml, .kmz, .zip (zipped shapefile), .gpkg.
    The result is not yet canonicalised; the caller passes it through the
    existing ``canonicalize_geojson`` to enforce the same size/vertex/repair
    rules as every other boundary.
    """
    ext = os.path.splitext(filename or "")[1].lower()
    if not data:
        raise BoundaryConversionError("The uploaded file is empty.")

    if ext in {".geojson", ".json"}:
        try:
            return json.loads(data.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BoundaryConversionError(f"Invalid GeoJSON: {exc}") from exc

    if ext not in {".kml", ".kmz", ".shp", ".zip", ".gpkg"}:
        raise BoundaryConversionError(
            "Unsupported boundary file. Use GeoJSON, KML, KMZ or a zipped shapefile."
        )

    try:
        import pyogrio
    except ImportError as exc:  # pragma: no cover - dependency is in requirements
        raise BoundaryConversionError("Boundary conversion is not available on this server.") from exc

    with tempfile.TemporaryDirectory(prefix="gc-boundary-") as tmp:
        safe_name = os.path.basename(filename) or "boundary"
        path = os.path.join(tmp, safe_name)
        with open(path, "wb") as handle:
            handle.write(data)

        if ext in {".kmz", ".zip"}:
            extract_dir = os.path.join(tmp, "extract")
            os.makedirs(extract_dir, exist_ok=True)
            try:
                with zipfile.ZipFile(path) as archive:
                    archive.extractall(extract_dir)
            except zipfile.BadZipFile as exc:
                raise BoundaryConversionError("The uploaded archive is not a valid zip file.") from exc
            target = _find_one(extract_dir, "*.kml", "KML file") if ext == ".kmz" else _find_one(extract_dir, "*.shp", "shapefile")
        else:
            target = path

        try:
            gdf = pyogrio.read_dataframe(target)
        except Exception as exc:
            raise BoundaryConversionError(f"Could not read the boundary file: {exc}") from exc
        if ext == ".shp":
            pass
        return _gdf_to_geojson(gdf)
