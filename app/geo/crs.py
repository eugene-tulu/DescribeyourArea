"""GeoJSON CRS helpers extracted from the legacy main.py monolith."""

from __future__ import annotations

from typing import Optional

from fastapi import HTTPException

_WGS84_NAMES = {"EPSG:4326", "OGC:CRS84", "URN:OGC:DEF:CRS:OGC:1.3:CRS84"}


def geojson_crs_name(geojson: dict) -> Optional[str]:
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


def reproject_coords(node, transformer):
    if isinstance(node, (list, tuple)):
        if len(node) >= 2 and all(isinstance(x, (int, float)) for x in node[:2]):
            x, y = transformer.transform(node[0], node[1])
            return [x, y] + list(node[2:])
        return [reproject_coords(item, transformer) for item in node]
    return node


def reproject_geojson_to_wgs84(geojson: dict, src_crs: Optional[str] = None) -> dict:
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
    current = geojson_crs_name(geojson) if declared else (src_crs or "EPSG:4326")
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
        out["coordinates"] = reproject_coords(out["coordinates"], transformer)
    if "geometry" in out and isinstance(out["geometry"], dict):
        out["geometry"] = reproject_geojson_to_wgs84(out["geometry"], current)
    if "features" in out and isinstance(out["features"], list):
        out["features"] = [reproject_geojson_to_wgs84(f, current) for f in out["features"]]
    if "geometries" in out and isinstance(out["geometries"], list):
        out["geometries"] = [reproject_geojson_to_wgs84(g, current) for g in out["geometries"]]
    out.pop("crs", None)
    return out
