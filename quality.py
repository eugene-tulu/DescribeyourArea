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


def portfolio_quality(features: list[dict]) -> dict[str, Any]:
    """Check a portfolio before it becomes a set of analyses.

    Duplicate names, invalid polygons and overlaps are portfolio-level defects;
    they cannot be seen when each site is uploaded alone. Overlaps are a warning,
    not a hard failure: adjacent management units can legitimately share a border.
    """
    from shapely.geometry import shape

    results = []
    shapes = []
    names: dict[str, int] = {}
    for feature in features:
        geometry = (feature.get("geometry") if feature.get("type") == "Feature"
                    else feature) or {}
        name = str((feature.get("properties") or {}).get("name")
                   or (feature.get("properties") or {}).get("Name")
                   or f"Site {len(results) + 1}")
        reasons = []
        parsed = None
        try:
            parsed = shape(geometry)
            if not parsed.is_valid:
                reasons.append("Invalid polygon geometry.")
            if parsed.is_empty or parsed.area <= 0:
                reasons.append("Polygon has no area.")
        except Exception:
            reasons.append("Geometry could not be parsed.")
        if name.strip().lower() in names:
            reasons.append("Duplicate site name in this portfolio.")
        names[name.strip().lower()] = 1
        shapes.append(parsed)
        results.append({
            "index": len(results), "name": name,
            "valid": parsed is not None and parsed.is_valid and not parsed.is_empty,
            "reasons": reasons, "overlaps": [],
        })

    for index, left in enumerate(shapes):
        if left is None or left.is_empty:
            continue
        for other_index in range(index + 1, len(shapes)):
            right = shapes[other_index]
            if right is None or right.is_empty:
                continue
            try:
                if not left.intersects(right):
                    continue
                overlap = left.intersection(right).area
                smaller = min(left.area, right.area) or 1
                share = overlap / smaller
                if share > 0.001:
                    results[index]["overlaps"].append({
                        "index": other_index, "share": round(share, 4),
                    })
                    results[other_index]["overlaps"].append({
                        "index": index, "share": round(share, 4),
                    })
                    results[index]["reasons"].append(
                        f"Overlaps {results[other_index]['name']} by {share * 100:.1f}% of the smaller site."
                    )
                    results[other_index]["reasons"].append(
                        f"Overlaps {results[index]['name']} by {share * 100:.1f}% of the smaller site."
                    )
            except Exception:
                continue
    return {
        "status": "ok" if all(row["valid"] for row in results) else "invalid",
        "features": results,
        "total": len(results),
        "invalid": sum(1 for row in results if not row["valid"]),
        "overlapping": sum(1 for row in results if row["overlaps"]),
    }
