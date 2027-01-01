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
import secrets
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

_LOCK = threading.Lock()
_ROLES = {"owner", "admin", "analyst", "viewer"}
# OWASP's current floor for PBKDF2-HMAC-SHA256. Existing hashes record their own
# iteration count and are rehashed on the next successful login, so raising this
# does not lock anyone out.
_PBKDF2_ITERATIONS = 600_000
_LEGACY_PBKDF2_ITERATIONS = 240_000
_MAX_EMAIL = 254
_MAX_PASSWORD = 1_024
# A portfolio is a boundary file, not a database dump. This is high enough for a
# county's worth of conservancies and low enough that the quadratic overlap pass
# cannot be turned into an hours-long request.
MAX_PORTFOLIO_SITES = int(os.getenv("MAX_PORTFOLIO_SITES", "500"))


def _valid_email(email: str) -> bool:
    """A linear email check, not a backtracking regex.

    The old pattern was tested before the length cap, so a 4 MB address could
    spend hours in the regex engine. Length first, exactly one ``@``, no
    whitespace, a dot in the domain and a plausible last label.
    """
    if not email or len(email) > _MAX_EMAIL or any(c.isspace() for c in email):
        return False
    if email.count("@") != 1:
        return False
    local, _, domain = email.partition("@")
    if not local or not domain or domain.startswith(".") or domain.endswith("."):
        return False
    if ".." in domain or "." not in domain:
        return False
    labels = domain.split(".")
    return all(label and len(label) <= 63 for label in labels) and len(labels[-1]) >= 2


def _path() -> Path:
    return Path(os.environ.get("USAGE_DIR", "/app/.usage")) / "workspace.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty() -> dict[str, Any]:
    return {"orgs": {}, "users": {}, "sessions": {}, "projects": {}, "invites": {},
            "api_keys": {}}


def _purge_sessions(data: dict[str, Any]) -> None:
    """Drop expired sessions while we already hold the lock.

    Sessions were never collected, so a long-lived deployment accumulated one
    record per login forever. Expiry is checked on read anyway; this bounds the
    file rather than changing who can authenticate.
    """
    now = datetime.now(timezone.utc)
    for key, row in list((data.get("sessions") or {}).items()):
        try:
            if datetime.fromisoformat(row["expires_at"]) < now:
                data["sessions"].pop(key, None)
        except (KeyError, TypeError, ValueError):
            data["sessions"].pop(key, None)


class WorkspaceCorrupted(RuntimeError):
    """Raised when the workspace file exists but cannot be trusted.

    Never return an empty workspace for an unreadable file: a subsequent save
    would otherwise persist an empty organisation/user/project store over real
    data.
    """


def _quarantine(path: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = path.with_name(f"{path.name}.corrupt-{stamp}")
    os.replace(path, target)
    return target


def _load() -> dict[str, Any]:
    path = _path()
    if not path.exists():
        return _empty()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        try:
            quarantined = _quarantine(path)
        except OSError:
            quarantined = None
        raise WorkspaceCorrupted(
            f"workspace data is unreadable at {path}; "
            f"quarantined={quarantined}"
        ) from exc
    if not isinstance(value, dict):
        try:
            quarantined = _quarantine(path)
        except OSError:
            quarantined = None
        raise WorkspaceCorrupted(
            f"workspace data is not a JSON object at {path}; quarantined={quarantined}"
        )
    return value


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


def _hash_password(password: str, salt: bytes,
                   iterations: int = _PBKDF2_ITERATIONS) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations).hex()


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# Plan entitlements, enforced at write time. ``None`` means unlimited.
# Unknown plans fail closed to trial limits rather than open.
PLAN_LIMITS = {
    "trial": {"seats": 1, "sites": 10},
    "starter": {"seats": 1, "sites": 10},
    "professional": {"seats": 5, "sites": 100},
    "enterprise": {"seats": None, "sites": None},
}


def plan_limits(plan: Optional[str]) -> dict[str, Optional[int]]:
    return PLAN_LIMITS.get(plan or "trial", PLAN_LIMITS["trial"])


def _trial_expired(org: dict[str, Any]) -> bool:
    if (org or {}).get("plan") != "trial":
        return False
    ends = org.get("trial_ends")
    if not ends:
        return False
    try:
        return datetime.fromisoformat(ends) < datetime.now(timezone.utc)
    except (TypeError, ValueError):
        return True


def _assert_active(user: dict[str, Any]) -> None:
    """Writes stop when a trial ends; reads and exports keep working."""
    if _trial_expired(user.get("org") or {}):
        raise PermissionError(
            "This trial has ended. Contact GeoContextualize to continue adding sites and watches; your existing projects remain readable.")


def org_id_for_email(email: str) -> Optional[str]:
    data = _load()
    for row in data["users"].values():
        if row.get("email") == email:
            return row.get("org_id")
    return None


def set_org_billing(org_id: str, *, plan: Optional[str] = None,
                    trial_ends: Optional[str] = None,
                    subscription_id: Optional[str] = None,
                    customer_id: Optional[str] = None,
                    billing_status: Optional[str] = None,
                    event_id: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Apply a verified billing webhook to an organisation, idempotently.

    Creem retries deliveries, so an event id already applied is a no-op.
    ``trial_ends`` doubles as the paid-through date for paid plans; the
    trial-expiry gate only reads it while the plan is ``trial``.
    """
    with _LOCK:
        data = _load()
        org = data["orgs"].get(org_id)
        if not org:
            return None
        events = org.setdefault("billing_events", [])
        if event_id and event_id in events:
            return {"id": org["id"], "plan": org.get("plan")}
        if event_id:
            org["billing_events"] = [*events[-49:], event_id]
        if plan:
            org["plan"] = plan
        if trial_ends is not None:
            org["trial_ends"] = trial_ends
        if subscription_id:
            org["subscription_id"] = subscription_id
        if customer_id:
            org["customer_id"] = customer_id
        if billing_status:
            org["billing_status"] = billing_status
        org["billing_updated_at"] = _now()
        _save(data)
        return {"id": org["id"], "plan": org.get("plan")}


def set_project_legacy_id(user: dict[str, Any], project_id: str, legacy_id: str) -> Optional[dict[str, Any]]:
    """Link a workspace project to its legacy dashboard record (bridge)."""
    with _LOCK:
        data = _load()
        row = data["projects"].get(project_id)
        if not row or row.get("org_id") != user["org"]["id"]:
            return None
        row["project_id"] = legacy_id
        _save(data)
        return row


def _user_view(user: dict[str, Any], org: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": user["id"], "email": user["email"], "name": user.get("name"),
        "role": user["role"],
        "org": {"id": org["id"], "name": org["name"], "plan": org.get("plan", "trial"),
                "trial_ends": org.get("trial_ends"),
                "limits": plan_limits(org.get("plan")),
                "trial_expired": _trial_expired(org)},
    }


def register(email: str, password: str, name: Optional[str], org_name: str) -> dict[str, Any]:
    email = (email or "").strip().lower()
    if not _valid_email(email):
        raise ValueError("Enter a valid email address.")
    if len(password or "") < 8:
        raise ValueError("Use a password of at least 8 characters.")
    if len(password or "") > _MAX_PASSWORD:
        raise ValueError(f"Use a password of at most {_MAX_PASSWORD} characters.")
    if not (org_name or "").strip():
        raise ValueError("Give your organisation a name.")
    with _LOCK:
        data = _load()
        _purge_sessions(data)
        if any(user.get("email") == email for user in data["users"].values()):
            raise ValueError("Those details cannot be used to create an account.")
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
            "role": "owner", "salt": salt.hex(), "iterations": _PBKDF2_ITERATIONS,
            "password": _hash_password(password, salt),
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
    password = password or ""
    # The same refusal for an unknown address and a wrong password, and a dummy
    # hash for the unknown case, so the response time does not enumerate users.
    dummy_salt = b"geocontextualize"
    if len(password) > _MAX_PASSWORD:
        _hash_password(password[:32], dummy_salt, _PBKDF2_ITERATIONS)
        raise ValueError("Email or password is incorrect.")
    with _LOCK:
        data = _load()
        _purge_sessions(data)
        user = next((row for row in data["users"].values() if row.get("email") == email), None)
        if not user:
            _hash_password(password or "x", dummy_salt, _PBKDF2_ITERATIONS)
            raise ValueError("Email or password is incorrect.")
        salt = bytes.fromhex(user["salt"])
        iterations = int(user.get("iterations") or _LEGACY_PBKDF2_ITERATIONS)
        if not hmac.compare_digest(user["password"], _hash_password(password, salt, iterations)):
            raise ValueError("Email or password is incorrect.")
        if iterations < _PBKDF2_ITERATIONS:
            replacement = secrets.token_bytes(16)
            user["salt"] = replacement.hex()
            user["iterations"] = _PBKDF2_ITERATIONS
            user["password"] = _hash_password(password, replacement)
        token = secrets.token_urlsafe(32)
        data["sessions"][_token_hash(token)] = {
            "user_id": user["id"], "created_at": _now(),
            "expires_at": (datetime.now(timezone.utc) + timedelta(days=30)).isoformat(),
        }
        _save(data)
        org = data["orgs"].get(user["org_id"]) or {}
        return {"token": token, "user": _user_view(user, org)}


def create_reset(email: str) -> Optional[str]:
    """Mint a one-hour password reset token when the address exists.

    The route always answers the same way, so this never tells a caller which
    emails have accounts.
    """
    email = (email or "").strip().lower()
    if not _valid_email(email):
        return None
    with _LOCK:
        data = _load()
        user = next((row for row in data["users"].values() if row.get("email") == email), None)
        if not user:
            return None
        now = datetime.now(timezone.utc)
        resets = data.setdefault("resets", {})
        for key in list(resets):
            try:
                if datetime.fromisoformat(resets[key]["expires_at"]) < now:
                    resets.pop(key, None)
            except (KeyError, TypeError, ValueError):
                resets.pop(key, None)
        token = secrets.token_urlsafe(32)
        resets[_token_hash(token)] = {
            "user_id": user["id"], "created_at": _now(),
            "expires_at": (now + timedelta(hours=1)).isoformat(),
        }
        _save(data)
        return token


def reset_password(token: str, password: str) -> str:
    if len(password or "") < 8:
        raise ValueError("Use a password of at least 8 characters.")
    if len(password or "") > _MAX_PASSWORD:
        raise ValueError(f"Use a password of at most {_MAX_PASSWORD} characters.")
    with _LOCK:
        data = _load()
        key = _token_hash(token or "")
        entry = (data.get("resets") or {}).get(key)
        if not entry:
            raise ValueError("This reset link is invalid or has expired.")
        try:
            if datetime.fromisoformat(entry["expires_at"]) < datetime.now(timezone.utc):
                data["resets"].pop(key, None)
                _save(data)
                raise ValueError("This reset link is invalid or has expired.")
        except ValueError:
            raise
        user = data["users"].get(entry.get("user_id"))
        if not user:
            raise ValueError("This reset link is invalid or has expired.")
        salt = secrets.token_bytes(16)
        user["salt"] = salt.hex()
        user["iterations"] = _PBKDF2_ITERATIONS
        user["password"] = _hash_password(password, salt)
        data["resets"].pop(key, None)
        for session_key, session in list((data.get("sessions") or {}).items()):
            if session.get("user_id") == user["id"]:
                data["sessions"].pop(session_key, None)
        _save(data)
        return user["email"]


def logout(token: str) -> None:
    with _LOCK:
        data = _load()
        data["sessions"].pop(_token_hash(token), None)
        _save(data)


def members(user: dict[str, Any]) -> list[dict[str, Any]]:
    data = _load()
    return [
        {"id": row["id"], "email": row["email"], "name": row.get("name"),
         "role": row["role"], "created_at": row.get("created_at")}
        for row in data["users"].values()
        if row.get("org_id") == user["org"]["id"]
    ]


def invite(user: dict[str, Any], email: str, role: str) -> dict[str, Any]:
    if user.get("role") not in {"owner", "admin"}:
        raise PermissionError("Only an owner or admin can invite people.")
    email = (email or "").strip().lower()
    if not _valid_email(email):
        raise ValueError("Enter a valid email address.")
    if role not in _ROLES or role == "owner":
        raise ValueError("Choose analyst, viewer or admin.")
    _assert_active(user)
    with _LOCK:
        data = _load()
        seats = plan_limits((data["orgs"].get(user["org"]["id"]) or {}).get("plan"))["seats"]
        if seats is not None:
            now = datetime.now(timezone.utc)
            current = sum(1 for row in data["users"].values()
                          if row.get("org_id") == user["org"]["id"])
            pending = 0
            for inv in (data.get("invites") or {}).values():
                if inv.get("org_id") != user["org"]["id"]:
                    continue
                try:
                    if datetime.fromisoformat(inv["expires_at"]) >= now:
                        pending += 1
                except (TypeError, ValueError, KeyError):
                    continue
            if current + pending >= seats:
                raise ValueError(
                    f"Seat limit reached ({seats} on this plan). Upgrade to add people.")
        if any(row.get("email") == email and row.get("org_id") == user["org"]["id"]
               for row in data["users"].values()):
            raise ValueError("That person is already in your organisation.")
        token = secrets.token_urlsafe(24)
        data.setdefault("invites", {})[_token_hash(token)] = {
            "org_id": user["org"]["id"], "email": email, "role": role,
            "invited_by": user["email"], "created_at": _now(),
            "expires_at": (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(),
        }
        _save(data)
    return {"token": token, "email": email, "role": role,
            "invite_url": f"/workspace?invite={token}"}


def accept_invite(token: str, password: str, name: Optional[str]) -> dict[str, Any]:
    if len(password or "") < 8:
        raise ValueError("Use a password of at least 8 characters.")
    if len(password or "") > _MAX_PASSWORD:
        raise ValueError(f"Use a password of at most {_MAX_PASSWORD} characters.")
    with _LOCK:
        data = _load()
        _purge_sessions(data)
        key = _token_hash(token or "")
        invite = data.get("invites", {}).get(key)
        if not invite:
            raise ValueError("This invitation is invalid or has already been used.")
        try:
            if datetime.fromisoformat(invite["expires_at"]) < datetime.now(timezone.utc):
                raise ValueError("This invitation has expired.")
        except ValueError:
            raise
        org = data["orgs"].get(invite["org_id"])
        if not org:
            raise ValueError("The organisation no longer exists.")
        if any(row.get("email") == invite["email"] for row in data["users"].values()):
            raise ValueError("Those details cannot be used to create an account.")
        user_id = f"usr_{secrets.token_hex(8)}"
        salt = secrets.token_bytes(16)
        data["users"][user_id] = {
            "id": user_id, "org_id": org["id"], "email": invite["email"],
            "name": (name or "").strip()[:120] or None, "role": invite["role"],
            "salt": salt.hex(), "iterations": _PBKDF2_ITERATIONS,
            "password": _hash_password(password, salt),
            "created_at": _now(),
        }
        data["invites"].pop(key, None)
        raw_token = secrets.token_urlsafe(32)
        data["sessions"][_token_hash(raw_token)] = {
            "user_id": user_id, "created_at": _now(),
            "expires_at": (datetime.now(timezone.utc) + timedelta(days=30)).isoformat(),
        }
        _save(data)
        return {"token": raw_token, "user": _user_view(data["users"][user_id], org)}


def auth_user(token: str) -> Optional[dict[str, Any]]:
    if not token:
        return None
    with _LOCK:
        data = _load()
        session = data["sessions"].get(_token_hash(token))
        if session:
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
        api_key = data.get("api_keys", {}).get(_token_hash(token))
        if not api_key:
            return None
        expires_at = api_key.get("expires_at")
        if expires_at:
            try:
                if datetime.fromisoformat(expires_at) < datetime.now(timezone.utc):
                    data.get("api_keys", {}).pop(_token_hash(token), None)
                    _save(data)
                    return None
            except (TypeError, ValueError):
                data.get("api_keys", {}).pop(_token_hash(token), None)
                _save(data)
                return None
        user = data["users"].get(api_key["user_id"])
        if not user:
            return None
        api_key["last_used_at"] = _now()
        _save(data)
        org = data["orgs"].get(user["org_id"]) or {}
        return _user_view(user, org)


def _can_write(user: dict[str, Any]) -> bool:
    return user.get("role") in {"owner", "admin", "analyst"}


def hydrate(row: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Attach the linked reading snapshot and field metadata to a workspace row.

    The workspace store keeps the site and lifecycle fields; the reading lives
    in the public project store. Without this join the card said "0/5 sources"
    right after a reading was attached, and the manifest had no summary.
    """
    if not row:
        return row
    out = dict(row)
    project_ref = out.get("project_id")
    if project_ref:
        try:
            import projects

            linked = projects.get(project_ref)
        except Exception:  # noqa: BLE001 - a missing store must not hide the row
            linked = None
        if linked:
            if linked.snapshot:
                out["last_summary"] = linked.snapshot
            out["field_file_name"] = linked.field_file_name or out.get("field_file_name")
            out["field_count"] = len(linked.records or [])
            out["cache_key"] = out.get("cache_key") or linked.cache_key
    return out


def list_projects(user: dict[str, Any]) -> list[dict[str, Any]]:
    data = _load()
    rows = [hydrate(row) for row in data["projects"].values() if row.get("org_id") == user["org"]["id"]]
    rows.sort(key=lambda row: row.get("updated_at", ""), reverse=True)
    return rows


def _new_project_row(user: dict[str, Any], payload: dict[str, Any], *,
                     now: Optional[str] = None) -> dict[str, Any]:
    geojson = payload.get("geojson")
    if not isinstance(geojson, dict):
        raise ValueError("Upload a polygon for this site.")
    project_id = f"wp_{secrets.token_hex(8)}"
    now = now or _now()
    return {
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
        "quality": payload.get("quality"),
        "review_status": "clear",
        "exception_reason": None,
        "version": 1,
        "comments": [],
        "cache_key": None,
        "project_id": None,
        "created_at": now,
        "updated_at": now,
        "versions": [{"version": 1, "at": now, "event": "created", "by": user["email"]}],
    }


def create_project(user: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    if not _can_write(user):
        raise PermissionError("Your role is read-only.")
    _assert_active(user)
    sites_cap = plan_limits(user["org"].get("plan"))["sites"]
    if sites_cap is not None and len(list_projects(user)) >= sites_cap:
        raise PermissionError(
            f"Site limit reached ({sites_cap} on this plan). Upgrade to add more sites.")
    row = _new_project_row(user, payload)
    with _LOCK:
        data = _load()
        data["projects"][row["id"]] = row
        _save(data)
    return row


def create_api_key(user: dict[str, Any], name: str) -> dict[str, Any]:
    if user.get("role") not in {"owner", "admin", "analyst"}:
        raise PermissionError("Your role cannot create API keys.")
    _assert_active(user)
    if user["org"].get("plan") not in {"professional", "enterprise"}:
        raise PermissionError("API keys are available on Professional and Enterprise plans.")
    raw = "geocon_" + secrets.token_urlsafe(32)
    key_id = f"key_{secrets.token_hex(6)}"
    with _LOCK:
        data = _load()
        now = datetime.now(timezone.utc)
        data.setdefault("api_keys", {})[_token_hash(raw)] = {
            "id": key_id, "user_id": user["id"], "org_id": user["org"]["id"],
            "name": (name or "API key")[:80], "prefix": raw[:14],
            "created_at": _now(), "last_used_at": None,
            # Keys used to be eternal. A year is long enough for an integration
            # and short enough that a leaked key stops working without a human
            # remembering it exists.
            "expires_at": (now + timedelta(days=365)).isoformat(),
        }
        _save(data)
    return {"id": key_id, "name": name or "API key", "key": raw}


def list_api_keys(user: dict[str, Any]) -> list[dict[str, Any]]:
    data = _load()
    return [
        {"id": row["id"], "name": row["name"], "prefix": row["prefix"],
         "created_at": row["created_at"], "last_used_at": row.get("last_used_at"),
         "expires_at": row.get("expires_at")}
        for row in data.get("api_keys", {}).values()
        if row.get("org_id") == user["org"]["id"]
    ]


def delete_api_key(user: dict[str, Any], key_id: str) -> bool:
    if user.get("role") not in {"owner", "admin"}:
        raise PermissionError("Only an owner or admin can revoke API keys.")
    with _LOCK:
        data = _load()
        for token_hash, row in list(data.get("api_keys", {}).items()):
            if row.get("id") == key_id and row.get("org_id") == user["org"]["id"]:
                data["api_keys"].pop(token_hash, None)
                _save(data)
                return True
    return False


def raw_project(project_id: str) -> Optional[dict[str, Any]]:
    data = _load()
    return data["projects"].get(project_id)


def due_watches(limit: int = 3) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    due = []
    for row in _load()["projects"].values():
        watch = row.get("watch") or {}
        if not watch.get("enabled"):
            continue
        next_check = watch.get("next_check_at")
        try:
            stale = not next_check or datetime.fromisoformat(next_check) <= now
        except Exception:
            stale = True
        if stale:
            due.append(row)
    due.sort(key=lambda row: row.get("updated_at", ""))
    return due[:limit]


def set_refresh_state(project_id: str, status: str, reason: Optional[str] = None) -> None:
    with _LOCK:
        data = _load()
        row = data["projects"].get(project_id)
        if not row:
            return
        row["refresh_status"] = status
        row["refresh_error"] = reason
        row["updated_at"] = _now()
        _save(data)


def record_refresh(project_id: str, summary: dict) -> Optional[dict[str, Any]]:
    """Store a refreshed reading and the changes since the prior one."""
    with _LOCK:
        data = _load()
        row = data["projects"].get(project_id)
        if not row:
            return None
        previous = row.get("last_summary") or {}
        if not previous and row.get("project_id"):
            previous = (hydrate(row) or {}).get("last_summary") or {}
        changes: list[str] = []
        def value(payload, key, default=None):
            return (payload or {}).get(key, default)
        old_rain = (previous.get("rainfall") or {}).get("summary") or {}
        new_rain = (summary.get("rainfall") or {}).get("summary") or {}
        old_anom = old_rain.get("latest_anomaly_pct")
        new_anom = new_rain.get("latest_anomaly_pct")
        if old_anom is not None and new_anom is not None and abs(new_anom - old_anom) >= 5:
            changes.append(f"Rainfall anomaly moved from {old_anom:.1f}% to {new_anom:.1f}%.")
        old_ndvi = (previous.get("ndvi") or {}).get("mean")
        new_ndvi = (summary.get("ndvi") or {}).get("mean")
        if old_ndvi is not None and new_ndvi is not None and abs(new_ndvi - old_ndvi) >= 0.02:
            changes.append(f"Mean NDVI moved from {old_ndvi:.2f} to {new_ndvi:.2f}.")
        old_change = ((previous.get("landcover_history") or {}).get("change") or {}).get("changed_pct")
        new_change = ((summary.get("landcover_history") or {}).get("change") or {}).get("changed_pct")
        if old_change is not None and new_change is not None and abs(new_change - old_change) >= 1:
            changes.append(f"Land-cover change moved from {old_change:.1f}% to {new_change:.1f}%.")
        for indicator, label in (("rainfall", "Rainfall"), ("ndvi", "Vegetation")):
            old_payload = previous.get(indicator) or {}
            new_payload = summary.get(indicator) or {}
            old_had_data = old_payload.get("status") == "ok" or bool(
                old_payload.get("series") or old_payload.get("mean") is not None)
            if new_payload.get("status") not in (None, "ok") and old_had_data:
                changes.append(f"{label} is unavailable in the refresh.")
        now = _now()
        row["previous_summary"] = previous
        row["last_summary"] = summary
        row["refresh_status"] = "ready"
        row["refresh_error"] = None
        initial = not previous
        if initial and not changes:
            changes = ["First reading attached — baseline recorded."]
        row["last_checked_at"] = now
        row["last_digest"] = changes
        row["next_check_at"] = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()
        row["review_status"] = "needs_review" if changes and not initial else "clear"
        row["version"] = int(row.get("version", 1)) + 1
        row["updated_at"] = now
        row.setdefault("versions", []).append({
            "version": row["version"], "at": now, "event": "refreshed",
            "by": "scheduler", "changes": changes,
        })
        if isinstance(row.get("watch"), dict):
            row["watch"]["last_checked_at"] = now
            row["watch"]["next_check_at"] = row["next_check_at"]
        data["projects"][project_id] = row
        _save(data)
        return row


def create_portfolio(user: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Create many sites at once, with portfolio-level quality checks."""
    if not _can_write(user):
        raise PermissionError("Your role is read-only.")
    features = payload.get("features")
    if not isinstance(features, list) or not features:
        raise ValueError("Upload a FeatureCollection with at least one site.")
    if len(features) > MAX_PORTFOLIO_SITES:
        raise ValueError(
            f"A portfolio may contain at most {MAX_PORTFOLIO_SITES} sites.")
    _assert_active(user)
    sites_cap = plan_limits(user["org"].get("plan"))["sites"]
    existing_sites = len(list_projects(user)) if sites_cap is not None else 0
    import quality

    report = quality.portfolio_quality(features)
    now = _now()
    created = []
    rejected = []
    for index, feature in enumerate(features):
        row = report["features"][index]
        if not row["valid"]:
            rejected.append({"index": index, "name": row["name"], "reasons": row["reasons"]})
            continue
        if sites_cap is not None and existing_sites + len(created) >= sites_cap:
            rejected.append({"index": index, "name": row["name"],
                             "reasons": [f"Site limit reached ({sites_cap} on this plan)."]})
            continue
        created.append(_new_project_row(user, {
            "name": row["name"],
            "portfolio": payload.get("portfolio"),
            "geojson": {"type": "Feature", "properties": feature.get("properties") or {},
                        "geometry": feature.get("geometry")},
            "window_start": payload.get("window_start"),
            "window_end": payload.get("window_end"),
            "datasets": payload.get("datasets"),
            "quality": {"valid": row["valid"], "reasons": row["reasons"],
                        "overlaps": row["overlaps"]},
        }, now=now))
    # One load and one save for the batch. The old loop called create_project
    # per site, each of which read and rewrote workspace.json, so a 400-site
    # import rewrote every other site 400 times: quadratic bytes for linear work.
    if created:
        with _LOCK:
            data = _load()
            for row in created:
                data["projects"][row["id"]] = row
            _save(data)
    return {"created": created, "rejected": rejected, "quality": report,
            "portfolio": payload.get("portfolio") or "My portfolio"}


def project(user: dict[str, Any], project_id: str) -> Optional[dict[str, Any]]:
    data = _load()
    row = data["projects"].get(project_id)
    if not row or row.get("org_id") != user["org"]["id"]:
        return None
    return hydrate(row)


def update_project(user: dict[str, Any], project_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    row = project(user, project_id)
    if not row:
        raise KeyError("Project not found.")
    # A viewer may add one non-empty comment and nothing else. The old check
    # asked whether *any* key was "comment" and then applied every field in the
    # patch, so ``{"comment": null, "name": "..."}`` passed the gate and renamed
    # the project. The role is checked before any mutation, and the patch is
    # narrowed to the one field the role permits.
    if user.get("role") == "viewer":
        text = str(patch.get("comment") or "").strip()
        if not text or set(patch) - {"comment"}:
            raise PermissionError("Your role is read-only.")
        patch = {"comment": text}
    elif not _can_write(user):
        raise PermissionError("Your role is read-only.")
    now = _now()
    changed = False
    for field in ("name", "portfolio", "status", "window_start", "window_end", "datasets",
                  "review_status", "exception_reason"):
        if field in patch and patch[field] is not None:
            row[field] = patch[field]
            changed = True
    if "watch" in patch:
        watch = row.get("watch") or {}
        watch.update(patch["watch"] or {})
        if watch.get("enabled") and not watch.get("next_check_at"):
            watch["next_check_at"] = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()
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
        evidence_changed = any(
            field in patch and patch[field] is not None
            for field in ("status", "window_start", "window_end", "datasets")
        )
        row["updated_at"] = now
        if evidence_changed:
            row["version"] = int(row.get("version", 1)) + 1
            row.setdefault("versions", []).append({
                "version": row["version"], "at": now, "event": "updated",
                "by": user["email"],
            })
        with _LOCK:
            data = _load()
            if data["projects"].get(project_id, {}).get("org_id") == user["org"]["id"]:
                data["projects"][project_id] = row
                _save(data)
    return row


def attach_reading(user: dict[str, Any], project_id: str, project_ref: str,
                   cache_key: Optional[str], product: Optional[str] = None,
                   summary: Optional[dict] = None, field_file_name: Optional[str] = None) -> dict[str, Any]:
    row = project(user, project_id)
    if not row:
        raise KeyError("Project not found.")
    if not _can_write(user):
        raise PermissionError("Your role is read-only.")
    now = _now()
    row["project_id"] = project_ref
    row["cache_key"] = cache_key
    if product:
        row["product"] = product
    if summary:
        row["last_summary"] = summary
    if field_file_name is not None:
        row["field_file_name"] = field_file_name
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
    if row.get("project_id"):
        try:
            import projects

            projects.delete(row["project_id"])
        except Exception:  # noqa: BLE001 - the workspace row is the source of truth
            pass
    return True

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
