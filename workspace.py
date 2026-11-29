"""Organisation workspace store.

This is a deliberately small, file-backed first implementation of the product
spine: organisations, users, roles, sessions, portfolio projects, versions,
comments and watches. It is not a substitute for a production identity
provider; the boundary is drawn so a Postgres/OIDC implementation can replace
this module without changing the API contract.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

_LOCK = threading.Lock()
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_ROLES = {"owner", "admin", "analyst", "viewer"}


def _path() -> Path:
    return Path(os.environ.get("USAGE_DIR", "/app/.usage")) / "workspace.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty() -> dict[str, Any]:
    return {"orgs": {}, "users": {}, "sessions": {}, "projects": {}}


def _load() -> dict[str, Any]:
    path = _path()
    if not path.exists():
        return _empty()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else _empty()
    except Exception:
        return _empty()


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


def _hash_password(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 240_000).hex()


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _user_view(user: dict[str, Any], org: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": user["id"], "email": user["email"], "name": user.get("name"),
        "role": user["role"],
        "org": {"id": org["id"], "name": org["name"], "plan": org.get("plan", "trial"),
                "trial_ends": org.get("trial_ends")},
    }


def register(email: str, password: str, name: Optional[str], org_name: str) -> dict[str, Any]:
    email = (email or "").strip().lower()
    if not _EMAIL.match(email) or len(email) > 254:
        raise ValueError("Enter a valid email address.")
    if len(password or "") < 8:
        raise ValueError("Use a password of at least 8 characters.")
    if not (org_name or "").strip():
        raise ValueError("Give your organisation a name.")
    with _LOCK:
        data = _load()
        if any(user.get("email") == email for user in data["users"].values()):
            raise ValueError("An account with that email already exists.")
        org_id = f"org_{secrets.token_hex(8)}"
        user_id = f"usr_{secrets.token_hex(8)}"
        salt = secrets.token_bytes(16)
        data["orgs"][org_id] = {
            "id": org_id, "name": org_name.strip()[:120], "plan": "trial",
            "trial_ends": (datetime.now(timezone.utc) + timedelta(days=14)).isoformat(),
            "created_at": _now(),
        }
        data["users"][user_id] = {
            "id": user_id, "org_id": org_id, "email": email,
            "name": (name or "").strip()[:120] or None,
            "role": "owner", "salt": salt.hex(), "password": _hash_password(password, salt),
            "created_at": _now(),
        }
        token = secrets.token_urlsafe(32)
        data["sessions"][_token_hash(token)] = {
            "user_id": user_id, "created_at": _now(),
            "expires_at": (datetime.now(timezone.utc) + timedelta(days=30)).isoformat(),
        }
        _save(data)
        return {"token": token, "user": _user_view(data["users"][user_id], data["orgs"][org_id])}


def login(email: str, password: str) -> dict[str, Any]:
    email = (email or "").strip().lower()
    with _LOCK:
        data = _load()
        user = next((row for row in data["users"].values() if row.get("email") == email), None)
        if not user:
            raise ValueError("Email or password is incorrect.")
        salt = bytes.fromhex(user["salt"])
        if not hmac.compare_digest(user["password"], _hash_password(password, bytes.fromhex(user["salt"]))):
            raise ValueError("Email or password is incorrect.")
        token = secrets.token_urlsafe(32)
        data["sessions"][_token_hash(token)] = {
            "user_id": user["id"], "created_at": _now(),
            "expires_at": (datetime.now(timezone.utc) + timedelta(days=30)).isoformat(),
        }
        _save(data)
        org = data["orgs"].get(user["org_id"]) or {}
        return {"token": token, "user": _user_view(user, org)}


def auth_user(token: str) -> Optional[dict[str, Any]]:
    if not token:
        return None
    with _LOCK:
        data = _load()
        session = data["sessions"].get(_token_hash(token))
        if not session:
            return None
        try:
            if datetime.fromisoformat(session["expires_at"]) < datetime.now(timezone.utc):
                return None
        except Exception:
            return None
        user = data["users"].get(session["user_id"])
        if not user:
            return None
        org = data["orgs"].get(user["org_id"]) or {}
        return _user_view(user, org)


def _can_write(user: dict[str, Any]) -> bool:
    return user.get("role") in {"owner", "admin", "analyst"}


def list_projects(user: dict[str, Any]) -> list[dict[str, Any]]:
    data = _load()
    rows = [row for row in data["projects"].values() if row.get("org_id") == user["org"]["id"]]
    rows.sort(key=lambda row: row.get("updated_at", ""), reverse=True)
    return rows


def create_project(user: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    if not _can_write(user):
        raise PermissionError("Your role is read-only.")
    geojson = payload.get("geojson")
    if not isinstance(geojson, dict):
        raise ValueError("Upload a polygon for this site.")
    project_id = f"wp_{secrets.token_hex(8)}"
    now = _now()
    row = {
        "id": project_id,
        "org_id": user["org"]["id"],
        "owner_id": user["id"],
        "owner": user.get("name") or user["email"],
        "name": str(payload.get("name") or "Untitled site")[:160],
        "portfolio": str(payload.get("portfolio") or "My portfolio")[:120],
        "status": "draft",
        "geojson": geojson,
        "window_start": payload.get("window_start"),
        "window_end": payload.get("window_end"),
        "datasets": payload.get("datasets") or ["dem", "landcover", "landcover_history", "ndvi", "rainfall"],
        "watch": {"enabled": False, "email": user["email"], "rules": "rainfall,vegetation,landcover"},
        "version": 1,
        "comments": [],
        "cache_key": None,
        "project_id": None,
        "created_at": now,
        "updated_at": now,
        "versions": [{"version": 1, "at": now, "event": "created", "by": user["email"]}],
    }
    with _LOCK:
        data = _load()
        data["projects"][project_id] = row
        _save(data)
    return row


def project(user: dict[str, Any], project_id: str) -> Optional[dict[str, Any]]:
    data = _load()
    row = data["projects"].get(project_id)
    if not row or row.get("org_id") != user["org"]["id"]:
        return None
    return row


def update_project(user: dict[str, Any], project_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    row = project(user, project_id)
    if not row:
        raise KeyError("Project not found.")
    is_comment = "comment" in patch
    if not _can_write(user) and not (is_comment and user.get("role") == "viewer"):
        raise PermissionError("Your role is read-only.")
    now = _now()
    changed = False
    for field in ("name", "portfolio", "status", "window_start", "window_end", "datasets"):
        if field in patch and patch[field] is not None:
            row[field] = patch[field]
            changed = True
    if "watch" in patch:
        watch = row.get("watch") or {}
        watch.update(patch["watch"] or {})
        row["watch"] = watch
        changed = True
    if patch.get("comment"):
        text = str(patch["comment"]).strip()
        if text:
            row.setdefault("comments", []).append({
                "id": f"c_{secrets.token_hex(5)}", "text": text[:2000],
                "by": user["email"], "at": now,
            })
            changed = True
    if changed:
        row["version"] = int(row.get("version", 1)) + 1
        row["updated_at"] = now
        row.setdefault("versions", []).append({
            "version": row["version"], "at": now,
            "event": "commented" if patch.get("comment") and not any(
                key in patch for key in ("name", "portfolio", "status", "watch", "datasets")
            ) else "updated",
            "by": user["email"],
        })
        with _LOCK:
            data = _load()
            if data["projects"].get(project_id, {}).get("org_id") == user["org"]["id"]:
                data["projects"][project_id] = row
                _save(data)
    return row


def attach_reading(user: dict[str, Any], project_id: str, project_ref: str,
                   cache_key: Optional[str]) -> dict[str, Any]:
    row = project(user, project_id)
    if not row:
        raise KeyError("Project not found.")
    if not _can_write(user):
        raise PermissionError("Your role is read-only.")
    now = _now()
    row["project_id"] = project_ref
    row["cache_key"] = cache_key
    row["status"] = "read"
    row["version"] = int(row.get("version", 1)) + 1
    row["updated_at"] = now
    row.setdefault("versions", []).append({
        "version": row["version"], "at": now, "event": "reading_attached", "by": user["email"],
    })
    with _LOCK:
        data = _load()
        if data["projects"].get(project_id, {}).get("org_id") == user["org"]["id"]:
            data["projects"][project_id] = row
            _save(data)
    return row


def delete_project(user: dict[str, Any], project_id: str) -> bool:
    row = project(user, project_id)
    if not row:
        return False
    if user.get("role") not in {"owner", "admin"}:
        raise PermissionError("Only an owner or admin can delete a project.")
    with _LOCK:
        data = _load()
        data["projects"].pop(project_id, None)
        _save(data)
    return True
