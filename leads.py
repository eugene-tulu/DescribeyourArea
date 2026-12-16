"""Lead capture for the reviewer checklist and pilot requests.

File-backed for the same reason as projects: one small JSON store, atomic writes,
and no dependency on a CRM before the sales motion is understood. A real CRM
integration is an adapter behind this module, not a rewrite of the endpoint.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_LOCK = threading.Lock()
_MAX_EMAIL = 254


def _valid_email(email: str) -> bool:
    """A linear email check, not a backtracking regex.

    The old pattern was applied before the length cap, so a 4 MB address could
    spend hours in the regex engine. Length first, one ``@``, no whitespace, a
    dotted domain and a plausible last label.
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
    return Path(os.environ.get("USAGE_DIR", "/app/.usage")) / "leads.json"


def _load() -> list[dict[str, Any]]:
    path = _path()
    if not path.exists():
        return []
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, list) else []
    except Exception:
        return []


def _save(rows: list[dict[str, Any]]) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(rows, stream)
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def add(email: str, company: Optional[str] = None, role: Optional[str] = None,
        use_case: Optional[str] = None, source: str = "checklist") -> dict[str, Any]:
    email = (email or "").strip().lower()
    if not _valid_email(email):
        raise ValueError("Enter a valid email address.")
    with _LOCK:
        rows = _load()
        existing = next((row for row in rows if row.get("email") == email), None)
        if existing:
            existing["last_seen_at"] = datetime.now(timezone.utc).isoformat()
            existing["source"] = source
            _save(rows)
            return existing
        row = {
            "id": f"lead_{len(rows) + 1:06d}",
            "email": email,
            "company": (company or "").strip()[:200] or None,
            "role": (role or "").strip()[:120] or None,
            "use_case": (use_case or "").strip()[:500] or None,
            "source": source[:80],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        rows.append(row)
        _save(rows)
        return row
