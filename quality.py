"""AOI geometry quality and rule-based confidence signals."""

from __future__ import annotations

from typing import Any, Optional


def _vertex_count(obj) -> int:
    """Positions in one geometry, including every part of a MultiPolygon."""
    exterior = getattr(obj, "exterior", None)
    if exterior is not None:
        return len(exterior.coords)
    return sum(_vertex_count(part) for part in getattr(obj, "geoms", ()))


def aoi_quality(geometry: dict) -> dict[str, Any]:
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union
    from shapely.validation import explain_validity

    if not geometry:
        return {"status": "unavailable", "valid": False, "reasons": ["No boundary geometry supplied."]}
    try:
        kind = str(geometry.get("type") or "").lower()
        if kind == "featurecollection":
            # The rectangle tool sends the drawn FeatureCollection, not one
            # Feature. Shapely has no FeatureCollection geometry, so the old
            # code refused every drawn rectangle with "Unknown geometry type"
            # while the analysis itself succeeded and rendered four modules.
            parts = [
                shape(feature.get("geometry"))
                for feature in geometry.get("features") or []
                if isinstance(feature, dict)
                and isinstance(feature.get("geometry"), dict)
                and str(feature["geometry"].get("type") or "").lower() != "geometrycollection"
            ]
            if not parts:
                raise ValueError("FeatureCollection has no polygonal features")
            obj = unary_union(parts)
        elif kind == "feature":
            obj = shape(geometry.get("geometry") or {})
        else:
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
    vertices = _vertex_count(obj)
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
    from shapely.strtree import STRtree

    results = []
    shapes = []
    names: dict[str, int] = {}
    max_overlaps = 20
    overflowed: set[int] = set()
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

    # An R-tree makes the pairwise pass proportional to actual intersections
    # rather than every possible pair. The old nested loop was O(N^2) geometry
    # calls: 2,000 polygons spent 26 seconds, and a 4 MB upload can hold far
    # more. The tree is built once; degenerate shapes sit in the list but are
    # excluded from the index.
    indexed = [i for i, geom in enumerate(shapes)
               if geom is not None and not geom.is_empty]
    try:
        tree = STRtree([shapes[i] for i in indexed])
    except Exception:
        tree = None

    def pairs(left_index: int):
        if tree is not None:
            for position in tree.query(shapes[left_index]):
                yield indexed[int(position)]
            return
        for other_index in range(left_index + 1, len(shapes)):
            yield other_index

    for index, left in enumerate(shapes):
        if left is None or left.is_empty:
            continue
        for other_index in pairs(index):
            if other_index <= index:
                continue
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
                    # A row's overlap list and reasons are response bytes that
                    # grew quadratically with the portfolio. Keep the first
                    # twenty detailed and summarise the rest, so one pathological
                    # import cannot produce a twelve-megabyte validation report.
                    if len(results[index]["overlaps"]) < max_overlaps:
                        results[index]["overlaps"].append({
                            "index": other_index, "share": round(share, 4),
                        })
                        results[index]["reasons"].append(
                            f"Overlaps {results[other_index]['name']} by {share * 100:.1f}% of the smaller site."
                        )
                    elif index not in overflowed:
                        overflowed.add(index)
                        results[index]["reasons"].append(
                            "Overlaps further sites; the list is truncated at "
                            f"{max_overlaps}."
                        )
                    if len(results[other_index]["overlaps"]) < max_overlaps:
                        results[other_index]["overlaps"].append({
                            "index": index, "share": round(share, 4),
                        })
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
