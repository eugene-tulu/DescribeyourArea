"""AOI geometry quality and rule-based confidence signals."""

from __future__ import annotations

from typing import Any, Optional


def aoi_quality(geometry: dict) -> dict[str, Any]:
    from shapely.geometry import mapping, shape
    from shapely.validation import explain_validity

    if not geometry:
        return {"status": "unavailable", "valid": False, "reasons": ["No boundary geometry supplied."]}
    try:
        obj = shape(geometry)
    except Exception as exc:
        return {"status": "unavailable", "valid": False, "reasons": [f"Geometry could not be parsed: {exc}"]}
    valid = bool(obj.is_valid)
    reasons = []
    if not valid:
        reasons.append(f"Boundary is invalid: {explain_validity(obj)}")
    if obj.is_empty:
        reasons.append("Boundary is empty.")
    if obj.area <= 0:
        reasons.append("Boundary has no area.")
    points = getattr(obj, "exterior", None)
    vertices = len(points.coords) if points is not None else 0
    if vertices < 4:
        reasons.append("Boundary has fewer than four vertices.")
    if not obj.is_simple and obj.is_valid:
        reasons.append("Boundary contains a self-touch; check the drawing.")
    return {
        "status": "ok" if valid and obj.area > 0 else "invalid",
        "valid": valid and obj.area > 0,
        "area_km2": None,
        "vertices": vertices,
        "reasons": reasons,
        "geojson": mapping(obj),
    }
