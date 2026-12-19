"""File-backed project store.

A project is one pipeline configuration: an AOI, a window, the datasets to read,
and the connectors that feed observations. The store is deliberately small and
file-based, matching the job/artefact design: one JSON per project, written
atomically, readable by the backend and (later) by a worker.

The project type is a view selector, not a fork: dMRV, conservancy, cooperative
and custom projects all run through the same enrich/evidence pipeline.
"""

from __future__ import annotations

import json
import os
import secrets
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import rainfall

from contract import Project, ProjectCreate, ProjectSummary


def _dir() -> Path:
    return Path(os.environ.get("PROJECTS_DIR", "/app/.usage/projects"))


def _path(project_id: str) -> Path:
    if not project_id or not all(c.isalnum() for c in project_id):
        raise ValueError("A project id must be alphanumeric.")
    return _dir() / f"{project_id}.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save(project: Project) -> None:
    directory = _dir()
    directory.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(project.model_dump(), stream)
        os.replace(temporary, _path(project.id))
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _geometry(geojson: dict) -> Optional[dict]:
    if not isinstance(geojson, dict):
        return None
    if geojson.get("type") == "FeatureCollection":
        features = geojson.get("features") or []
        return features[0].get("geometry") if features else None
    if geojson.get("type") == "Feature":
        return geojson.get("geometry")
    return geojson


def _build(data: ProjectCreate, *, org_id: Optional[str], now: str) -> Project:
    geometry = _geometry(data.geojson)
    cache_key = rainfall.geometry_hash(geometry) if geometry else None
    fields = data.model_dump()
    fields.pop("org_id", None)
    # Connector configs arrive from the browser and carry KoBo/ArcGIS/
    # EarthRanger tokens. Persisting those turned the project file into a
    # credential store that any read of the project would disclose. The token is
    # supplied again at ingest time instead, so only non-secret routing survives.
    fields["connectors"] = [
        {**connector, "config": _redact(connector.get("config") or {})}
        for connector in fields.get("connectors") or []
    ]
    return Project(
        id=secrets.token_hex(8),
        created_at=now,
        updated_at=now,
        cache_key=cache_key,
        org_id=org_id,
        **fields,
    )


def create(data: ProjectCreate, *, org_id: Optional[str] = None) -> Project:
    project = _build(data, org_id=org_id, now=_now())
    _save(project)
    return project


_SECRET_KEYS = (
    "token", "password", "secret", "api_key", "apikey", "authorization",
    "auth", "cookie", "credential", "private_key", "access_key",
)


def _redact(value):
    """Remove credential-bearing members from connector configuration."""
    if isinstance(value, dict):
        return {
            key: _redact(item)
            for key, item in value.items()
            if not any(marker in str(key).lower() for marker in _SECRET_KEYS)
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _strip_private(value):
    """Remove geometry and server paths from a stored snapshot at any depth."""
    if isinstance(value, dict):
        return {
            key: _strip_private(item)
            for key, item in value.items()
            if key not in {"geometry", "tile_path", "cog_path"}
        }
    if isinstance(value, list):
        return [_strip_private(item) for item in value]
    return value


def view(project: Project) -> dict:
    """The project as a client may see it.

    Connector configs are where the UI stores KoBo/ArcGIS/EarthRanger tokens, so
    they are scrubbed rather than published. The project id is itself an opaque
    16-hex capability used by shared dashboards; it is not a list endpoint, and
    the write paths require workspace ownership. Snapshots recorded before the
    fix may still carry geometry and tile paths, so they are stripped on the way
    out as well as at write time.
    """
    payload = project.model_dump()
    payload["connectors"] = [
        {**connector, "config": _redact(connector.get("config") or {})}
        for connector in payload.get("connectors") or []
    ]
    payload["snapshot"] = _strip_private(payload.get("snapshot"))
    return payload


def get(project_id: str) -> Optional[Project]:
    path = _path(project_id)
    if not path.exists():
        return None
    return Project.model_validate_json(path.read_text(encoding="utf-8"))


_UNSET = object()


def save_records(project_id: str, records: list, snapshot=None, field_file_name=_UNSET) -> Optional[Project]:
    project = get(project_id)
    if not project:
        return None
    changes = {
        "records": [record.model_dump() if hasattr(record, "model_dump") else record
                    for record in records],
        "snapshot": snapshot,
        "updated_at": _now(),
    }
    if field_file_name is not _UNSET:
        changes["field_file_name"] = field_file_name
    updated = project.model_copy(update=changes)
    _save(updated)
    return updated


def list_projects() -> list[ProjectSummary]:
    directory = _dir()
    if not directory.exists():
        return []
    summaries: list[ProjectSummary] = []
    for path in sorted(directory.glob("*.json")):
        try:
            project = Project.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        summaries.append(ProjectSummary(
            id=project.id,
            name=project.name,
            type=project.type,
            created_at=project.created_at,
            connectors=len(project.connectors),
        ))
    return summaries


def delete(project_id: str) -> bool:
    path = _path(project_id)
    if not path.exists():
        return False
    path.unlink()
    return True