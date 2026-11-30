"""Queued evidence jobs for platform partners."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_LOCK = threading.Lock()


def _path() -> Path:
    return Path(os.environ.get("USAGE_DIR", "/app/.usage")) / "partner_jobs.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load() -> dict[str, Any]:
    path = _path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save(data: dict[str, Any]) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def create(org_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    job_id = f"ev_{secrets.token_hex(8)}"
    job = {
        "id": job_id, "org_id": org_id, "status": "queued",
        "created_at": _now(), "updated_at": _now(),
        "request": {
            "geojson": payload.get("geojson"),
            "window_start": payload.get("window_start"),
            "window_end": payload.get("window_end"),
            "datasets": payload.get("datasets") or ["dem", "landcover", "landcover_history", "ndvi", "rainfall"],
            "product": payload.get("product") or "rainfall",
        },
        "summary": None, "error": None,
    }
    with _LOCK:
        data = _load()
        data[job_id] = job
        _save(data)
    return job


def get(org_id: str, job_id: str) -> Optional[dict[str, Any]]:
    job = _load().get(job_id)
    if not job or job.get("org_id") != org_id:
        return None
    return job


def _update(job_id: str, **fields: Any) -> None:
    with _LOCK:
        data = _load()
        if job_id in data:
            data[job_id].update(fields)
            data[job_id]["updated_at"] = _now()
            _save(data)


async def run(job_id: str) -> None:
    job = _load().get(job_id)
    if not job:
        return
    _update(job_id, status="running")
    try:
        import main

        request = job["request"]
        result = await main.generate_context(
            main.GeoJSONRequest(geojson=request["geojson"], product=request["product"]),
            http_request=None,
            datasets=",".join(request["datasets"]),
            window_start=request["window_start"],
            window_end=request["window_end"],
        )
        summary = result.get("summary", result) if isinstance(result, dict) else {}
        geometry = ((request.get("geojson") or {}).get("geometry")
                    if (request.get("geojson") or {}).get("type") == "Feature"
                    else (request.get("geojson") or {}))
        selected = request.get("datasets") or []
        # A partner baseline is not complete with a single land-cover date or a
        # rainfall module that has no stored series. The async job is exactly the
        # place to pay those costs once, off the request path.
        if geometry and "landcover_history" in selected:
            try:
                import indicators
                from main import _feature_bbox
                history = await indicators._compute_landcover_history(
                    _feature_bbox({"type": "Feature", "properties": {}, "geometry": geometry}),
                    geometry,
                    request.get("window_start") or "2017-01-01",
                    request.get("window_end") or datetime.now(timezone.utc).date().isoformat(),
                )
                summary["landcover_history"] = history
            except Exception as exc:  # noqa: BLE001 - keep the rest of the reading
                summary["landcover_history"] = {"status": "unavailable", "reason": type(exc).__name__}
        if geometry and "rainfall" in selected:
            try:
                import rainfall
                rain = await asyncio.to_thread(
                    rainfall.build_and_cache,
                    geometry,
                    start=request.get("window_start") or "2025-01-01",
                    source=request.get("product") or "rainfall",
                    product=request.get("product") or "rainfall",
                    label=None,
                )
                summary["rainfall"] = rain
            except Exception as exc:  # noqa: BLE001
                summary["rainfall"] = {"status": "unavailable", "reason": type(exc).__name__}
        _update(job_id, status="ready", summary=summary)
    except Exception as exc:  # noqa: BLE001 - report the job, never crash the API
        _update(job_id, status="failed", error=str(exc)[:500])
