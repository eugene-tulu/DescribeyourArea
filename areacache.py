"""Short-lived storage for study-area outlines behind map tile URLs.

A tile URL cannot carry a 73 KB polygon: nginx and Cloudflare cap request URIs
well below that, and the browser silently shows a basemap with no overlay. The
analysis already computes a stable geometry hash, so the outline is written here
once and the tile route is addressed by that key instead. Nothing here is a
share link or an authorisation boundary; the key is the same opaque hash the
rainfall cache already uses, and the entry expires on its own.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

_LOCK_SUFFIX = ".tmp"
_MAX_ENTRIES = int(os.getenv("GEOCONTEXT_AREA_CACHE_ENTRIES", "500"))
_TTL_SECONDS = float(os.getenv("GEOCONTEXT_AREA_CACHE_SECONDS", "86400"))
_KEY = re.compile(r"^[0-9a-f]{32}$")


def _dir() -> Path:
    import rainfall

    return rainfall.cache_dir() / "area-cache"


def _path(key: str) -> Path:
    return _dir() / f"{key}.json"


def save(geometry: dict[str, Any], bbox: list[float], *,
         key: Optional[str] = None) -> str:
    """Record one outline and return the 32-hex key that addresses it."""
    import rainfall

    key = key or rainfall.geometry_hash(geometry)
    if not _KEY.fullmatch(key):
        raise ValueError("area key must be 32 hexadecimal characters")
    target = _path(key)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(_LOCK_SUFFIX)
    temporary.write_text(json.dumps({
        "key": key,
        "geometry": geometry,
        "bbox": [float(value) for value in bbox],
        "saved_at": time.time(),
    }, sort_keys=True, separators=(",", ":")))
    os.replace(temporary, target)
    _prune()
    return key


def load(key: str) -> Optional[dict[str, Any]]:
    """The outline for a key, or None when absent, malformed or expired."""
    if not _KEY.fullmatch(str(key or "")):
        return None
    path = _path(str(key))
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    saved_at = payload.get("saved_at")
    if not isinstance(saved_at, (int, float)) or time.time() - saved_at > _TTL_SECONDS:
        try:
            path.unlink()
        except OSError:
            pass
        return None
    geometry = payload.get("geometry")
    bbox = payload.get("bbox")
    if not isinstance(geometry, dict) or not isinstance(bbox, list) or len(bbox) != 4:
        return None
    return payload


def _prune() -> None:
    """Bound the directory by age and count, oldest first.

    Every distinct drawn or uploaded outline writes one small file. Without a
    bound a public map would accumulate one per selection forever. The ttl is
    generous enough for a browser session and small enough that an abandoned
    outline is gone the next day.
    """
    now = time.time()
    entries: list[tuple[float, Path]] = []
    try:
        for path in _dir().glob("*.json"):
            try:
                payload = json.loads(path.read_text())
                saved_at = float(payload.get("saved_at") or 0)
            except (OSError, ValueError):
                saved_at = 0.0
            if saved_at <= 0 or now - saved_at > _TTL_SECONDS:
                try:
                    path.unlink()
                except OSError:
                    pass
                continue
            entries.append((saved_at, path))
    except OSError:
        return
    if len(entries) <= _MAX_ENTRIES:
        return
    entries.sort()
    for _saved_at, path in entries[:len(entries) - _MAX_ENTRIES]:
        try:
            path.unlink()
        except OSError:
            pass
