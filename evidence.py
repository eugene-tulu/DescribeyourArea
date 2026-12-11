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

    manifest = {
        "schema": "geocontext.evidence-manifest.v1",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "application_version": app_version,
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
