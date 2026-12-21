"""Evidence-pack helpers extracted from main.py: module health, confidence
grading, and the one canonical evidence manifest.

Kept dependency-light (stdlib only, plus a local quality import inside
_confidence) so the manifest/confidence rules can be tested without the
full API module. main.py re-exports these names; callers pass APP_VERSION
explicitly to the manifest builder.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from typing import Any, Optional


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


def _confidence(geom, requested, dem, landcover, ndvi, rain, history=None):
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
    if history is not None or "landcover_history" in (requested or ()):
        if isinstance(history, dict) and history:
            change = history.get("change") if isinstance(history.get("change"), dict) else {}
            extra = []
            if not _module_ok(history):
                reason = (history.get("warning") or history.get("caveat")
                          or history.get("message") or "No usable land-cover history result.")
                rows.append({"label": "Land-cover history", "grade": "low", "reasons": [reason]})
            elif change and change.get("status") == "ok":
                if history.get("warning"):
                    extra.append(history["warning"])
                extra.append("Annual 10 m classifications compared cell by cell; change is not a causal attribution.")
                rows.append({"label": "Land-cover history",
                             "grade": "medium" if extra else "high", "reasons": extra or ["Complete annual comparison."]})
            else:
                extra.append("Annual maps are present, but the cell-by-cell change table is not in this reading.")
                rows.append({"label": "Land-cover history", "grade": "medium", "reasons": extra})
        elif "landcover_history" in (requested or ()):
            rows.append({"label": "Land-cover history", "grade": "low",
                         "reasons": ["Land-cover history was not included in this reading."]})
    if "rainfall" in requested:
        months = len((rain or {}).get("series") or []) if isinstance(rain, dict) else 0
        extra = []
        if 0 < months < 10:
            extra.append(f"Only {months} months are available in this window.")
        prelim = (rain or {}).get("preliminary_months") or [] if isinstance(rain, dict) else []
        if prelim:
            extra.append(
                f"Includes {len(prelim)} preliminary CHIRPS v3 month"
                f"{'s' if len(prelim) != 1 else ''}: provisional values may be revised."
            )
        fallback = (rain or {}).get("fallback") if isinstance(rain, dict) else None
        if isinstance(fallback, dict) and fallback.get("message"):
            extra.append(str(fallback.get("message")))
        add("Rainfall", rain, months >= 10, tuple(extra))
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


_EVIDENCE_KEYS = ("dem", "landcover", "landcover_history", "ndvi", "rainfall",
                  "chirps", "vegetation_series")


def _bbox_area_km2(boundary) -> Optional[float]:
    """Approximate equal-area size of an outline's bounding box, in km².

    Used only when the summary did not carry analysis.bbox_area_km2, so a
    manifest's area block is the same figure a reader sees instead of null.
    """
    def walk(node, box):
        if not isinstance(node, list):
            return box
        if len(node) >= 2 and isinstance(node[0], (int, float)) and isinstance(node[1], (int, float)):
            box[0] = min(box[0], node[0]); box[1] = min(box[1], node[1])
            box[2] = max(box[2], node[0]); box[3] = max(box[3], node[1])
            return box
        for child in node:
            box = walk(child, box)
        return box

    geo = boundary.get("geometry") if isinstance(boundary, dict) and boundary.get("type") == "Feature" else boundary
    if isinstance(geo, dict) and geo.get("type") == "FeatureCollection":
        boxes = [walk(feature.get("geometry"), [float("inf"), float("inf"), float("-inf"), float("-inf")])
                 for feature in geo.get("features") or [] if isinstance(feature, dict)]
        boxes = [b for b in boxes if b[0] != float("inf")]
        if not boxes:
            return None
        box = [min(b[0] for b in boxes), min(b[1] for b in boxes),
               max(b[2] for b in boxes), max(b[3] for b in boxes)]
    elif isinstance(geo, dict):
        box = walk(geo.get("coordinates"), [float("inf"), float("inf"), float("-inf"), float("-inf")])
    else:
        return None
    if box[0] == float("inf"):
        return None
    import math
    mid = math.radians((box[1] + box[3]) / 2.0)
    width = (box[2] - box[0]) * 111.32 * math.cos(mid)
    height = (box[3] - box[1]) * 110.57
    return round(abs(width * height), 2)


def geodesic_area_km2(geometry) -> Optional[float]:
    """True polygon geodesic area in km², matching client/lib/portfolio.ts.

    Spherical excess with R = 6371.0088 km (the same formula the workspace uses),
    so every surface reports one number. Hole rings are subtracted; a
    FeatureCollection sums its features. Bounding-box area is a separate figure
    used only for read limits and labelled as such.
    """
    import math

    geo = geometry
    if isinstance(geo, dict) and geo.get("type") == "Feature":
        geo = geo.get("geometry")
    if not isinstance(geo, dict):
        return None
    if geo.get("type") == "FeatureCollection":
        total = 0.0
        seen = False
        for feature in geo.get("features") or []:
            value = geodesic_area_km2(feature)
            if value is not None:
                total += value
                seen = True
        return total if seen else None

    def ring_area(ring) -> float:
        if not isinstance(ring, list) or len(ring) < 3:
            return 0.0
        total = 0.0
        for index in range(len(ring)):
            first, second = ring[index], ring[(index + 1) % len(ring)]
            if not (isinstance(first, (list, tuple)) and isinstance(second, (list, tuple))
                    and len(first) >= 2 and len(second) >= 2):
                return 0.0
            lon1, lat1 = float(first[0]), float(first[1])
            lon2, lat2 = float(second[0]), float(second[1])
            total += ((lon2 - lon1) * math.pi / 180.0) * (
                math.sin(lat1 * math.pi / 180.0) + math.sin(lat2 * math.pi / 180.0)
            )
        return abs(total * 6371.0088 * 6371.0088 / 2.0)

    kind = geo.get("type")
    if kind == "Polygon":
        rings = geo.get("coordinates") or []
        if not rings:
            return None
        return max(0.0, ring_area(rings[0]) - sum(ring_area(hole) for hole in rings[1:]))
    if kind == "MultiPolygon":
        total = 0.0
        for rings in geo.get("coordinates") or []:
            if rings:
                total += max(0.0, ring_area(rings[0]) - sum(ring_area(hole) for hole in rings[1:]))
        return total
    return None


def _round_area(value) -> Optional[float]:
    return round(float(value), 2) if isinstance(value, (int, float)) else None


def normalise_summary(summary, boundary=None):
    """One summary shape whose confidence and caveats match its payloads.

    Background jobs merge rainfall, history and vegetation into a summary after
    the first response. The old confidence and the "Rainfall: unavailable"
    caveat stayed behind, so a completed reading could call itself
    "Not yet defensible" and list rainfall as missing while showing it. Every
    server writer (attach, refresh, manifest, report) passes through here.
    """
    if not isinstance(summary, dict):
        return {}
    out = dict(summary)
    rain = out.get("rainfall") if isinstance(out.get("rainfall"), dict) else {}
    rain_ok = bool(rain) and _module_ok(rain) and bool(rain.get("series"))
    landcover = out.get("landcover")
    if isinstance(landcover, dict) and landcover.get("source") == "io-lulc-annual-v02":
        landcover = dict(landcover)
        landcover["source"] = "Esri 10 m Land Cover (Impact Observatory)"
        out["landcover"] = landcover
    requested = ("dem", "landcover", "ndvi", "rainfall")
    if out.get("landcover_history"):
        requested = requested + ("landcover_history",)
    try:
        out["confidence"] = _confidence(
            boundary or {},
            requested,
            out.get("dem"),
            out.get("landcover"),
            out.get("ndvi"),
            rain,
            out.get("landcover_history"),
        )
    except Exception:  # noqa: BLE001 - confidence must never break a save
        pass
    if boundary and isinstance(out.get("analysis"), dict):
        analysis = dict(out["analysis"])
        if not isinstance(analysis.get("area_km2"), (int, float)):
            computed = geodesic_area_km2(boundary)
            if computed is not None:
                analysis["area_km2"] = _round_area(computed)
        out["analysis"] = analysis
    caveats = []
    for item in out.get("caveats") or []:
        text = str(item)
        low = text.lower()
        if rain_ok and "rainfall" in low and any(
                token in low for token in ("unavailable", "not computed", "no_precomputed", "no usable", "not yet")):
            continue
        caveats.append(text)
    if "caveats" in out:
        out["caveats"] = caveats
    return out


def _evidence_manifest(boundary, summary, *, datasets=None, window=None, extra=None, app_version="unknown"):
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
        source_block = {
            "product": payload.get("product") or key,
            "status": payload.get("status"),
            "source": payload.get("source") or payload.get("source_collection") or evidence.get("source"),
            "version": payload.get("version") or evidence.get("version"),
            "doi": payload.get("doi") or evidence.get("doi"),
            "license": payload.get("license") or evidence.get("license"),
            "licence": payload.get("licence") or payload.get("license") or evidence.get("license"),
            "license_url": payload.get("license_url") or evidence.get("license_url"),
            "attribution": payload.get("attribution") or payload.get("citation") or evidence.get("attribution"),
            "reference_period": payload.get("reference_period") or evidence.get("reference_period"),
            "resolution_m": payload.get("resolution_m"),
            "resolution_km": payload.get("resolution_km"),
            "window": payload.get("window") or payload.get("requested_window"),
            "warning": payload.get("warning"),
            "caveat": payload.get("caveat"),
        }
        for extra_key in ("requested_product", "preliminary_months", "final_through",
                          "preliminary_through", "unreadable_months", "fallback", "evidence"):
            if payload.get(extra_key) is not None:
                source_block[extra_key] = payload.get(extra_key)
        sources[key] = source_block

    def _hash(value) -> str:
        canonical = json.dumps(value or {}, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    analysis = summary.get("analysis") if isinstance(summary.get("analysis"), dict) else {}
    admin = summary.get("admin") if isinstance(summary.get("admin"), dict) else {}
    label_parts = [admin.get("country") or summary.get("country"), admin.get("admin1"), admin.get("admin2")]
    polygon_area = analysis.get("area_km2")
    if not isinstance(polygon_area, (int, float)):
        polygon_area = geodesic_area_km2(boundary)
    bbox_area = analysis.get("bbox_area_km2")
    if not isinstance(bbox_area, (int, float)):
        bbox_area = _bbox_area_km2(boundary)
    area = {
        "label": (extra or {}).get("name") or " · ".join(str(p) for p in label_parts if p) or None,
        "area_km2": _round_area(polygon_area),
        "area_definition": "true polygon geodesic area (spherical R=6371.0088 km)",
        "bbox_area_km2": _round_area(bbox_area),
        "bbox_area_label": "bounding-box area",
        "bbox": analysis.get("bbox") or None,
        "quality": (extra or {}).get("quality"),
    }
    manifest = {
        "schema": "geocontext.evidence-manifest.v1",
        "status": (extra or {}).get("status") or "draft",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "application_version": app_version,
        "datasets": list(datasets) if datasets else sorted(sources),
        "window": window or {},
        "boundary_sha256": _hash(boundary),
        "summary_sha256": _hash(summary),
        "area": area,
        "sources": sources,
        "confidence": summary.get("confidence"),
    }
    if (extra or {}).get("cache_key"):
        manifest["cache_key"] = (extra or {}).get("cache_key")
    if extra:
        manifest.update(extra)
    return manifest
