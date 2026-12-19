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
    try:
        out["confidence"] = _confidence(
            boundary or {},
            requested,
            out.get("dem"),
            out.get("landcover"),
            out.get("ndvi"),
            rain,
        )
    except Exception:  # noqa: BLE001 - confidence must never break a save
        pass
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

    analysis = summary.get("analysis") if isinstance(summary.get("analysis"), dict) else {}
    admin = summary.get("admin") if isinstance(summary.get("admin"), dict) else {}
    label_parts = [admin.get("country") or summary.get("country"), admin.get("admin1"), admin.get("admin2")]
    area = {
        "label": (extra or {}).get("name") or " · ".join(str(p) for p in label_parts if p) or None,
        "bbox_area_km2": analysis.get("bbox_area_km2") if isinstance(analysis.get("bbox_area_km2"), (int, float)) else _bbox_area_km2(boundary),
        "bbox": analysis.get("bbox") or None,
        "quality": (extra or {}).get("quality"),
    }
    manifest = {
        "schema": "geocontext.evidence-manifest.v1",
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
