"""Connector adapters: turn a source into the pipeline's observation shape.

The pipeline is source-agnostic. Each connector knows how to authenticate,
query and map its fields; everything after `features_to_observations` is the
same enrich/evidence path. ArcGIS/Survey123 is first because it is the common
collector in the Mara and dMRV workflows; KoboToolbox and EarthRanger follow
the same interface. ODK has no live fetcher: ODK exports arrive through the
CSV/GeoJSON upload path in the field panel.
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import urlencode, urlparse

import requests
from shapely.geometry import shape

from contract import Observation


class ConnectorError(Exception):
    pass


def arcgis_query_url(
    base_url: str,
    layer: str,
    bbox: list[float],
    where: Optional[str] = None,
    token: Optional[str] = None,
    limit: int = 2000,
) -> str:
    base = (base_url or "").strip().rstrip("/")
    if not base:
        raise ConnectorError("An ArcGIS service URL is required.")
    if len(bbox) != 4:
        raise ConnectorError("The AOI bbox must be [minLon, minLat, maxLon, maxLat].")

    if base.endswith("/query"):
        query_url = base
    elif re.search(r"/(MapServer|FeatureServer)(/\d+)?$", base):
        query_url = f"{base}/query" if re.search(r"/\d+$", base) else f"{base}/{layer}/query"
    else:
        query_url = f"{base}/{layer}/query"

    params = {
        "where": where or "1=1",
        "geometry": ",".join(str(value) for value in bbox),
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "*",
        "returnGeometry": "true",
        "f": "geojson",
        "resultRecordCount": str(limit),
    }
    if token:
        params["token"] = token
    return f"{query_url}?{urlencode(params)}"


_MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class UnsafeTarget(ConnectorError):
    """A source URL that would reach the host or its private network."""


def _is_public_address(address: str) -> bool:
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        return False
    return not (
        parsed.is_private or parsed.is_loopback or parsed.is_link_local
        or parsed.is_multicast or parsed.is_reserved or parsed.is_unspecified
        or getattr(parsed, "is_site_local", False)
    )


def validate_source_url(url: str) -> str:
    """Refuse a source URL that is not a public HTTP(S) destination.

    Connector URLs arrive from the client, and the backend container can reach
    the cloud metadata service and its own compose neighbours. Resolving the host
    here and rejecting private, loopback, link-local and reserved addresses is
    what stops that fetch becoming an SSRF oracle; redirects are disabled at the
    request so a public name cannot bounce to 169.254.169.254.
    """
    parsed = urlparse(str(url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise UnsafeTarget("the source URL must be http or https")
    if parsed.username or parsed.password:
        raise UnsafeTarget("credentials are not allowed in the source URL")
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80),
                                   proto=socket.IPPROTO_TCP)
    except (socket.gaierror, OSError, ValueError):
        # An unresolvable name cannot reach anything; the fetch itself will fail
        # and report the same generic message. Refusing here would turn a DNS
        # outage into a different error, and it is not what SSRF protection is.
        return str(url).strip()
    addresses = {info[4][0] for info in infos}
    if not addresses or not all(_is_public_address(address) for address in addresses):
        raise UnsafeTarget("the source host is not a public address")
    return str(url).strip()


def _safe_get_json(url: str, *, params: Optional[dict[str, Any]] = None,
                   headers: Optional[dict[str, str]] = None) -> Any:
    """GET one connector URL with SSRF guards and a bounded body."""
    validate_source_url(url)
    response = requests.get(
        url, params=params, headers=headers, timeout=(10, 30),
        allow_redirects=False,
    )
    if response.is_redirect is True or response.is_permanent_redirect is True:
        raise ConnectorError("the source redirected unexpectedly")
    response.raise_for_status()
    length = response.headers.get("content-length") if response.headers else None
    if length:
        try:
            if int(length) > _MAX_RESPONSE_BYTES:
                raise ConnectorError("the source response was too large")
        except (TypeError, ValueError):
            pass
    payload = response.json()
    if len(json.dumps(payload, separators=(",", ":"))) > _MAX_RESPONSE_BYTES:
        raise ConnectorError("the source response was too large")
    return payload


def _epoch_to_iso(value: Any) -> Optional[str]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(value / 1000, tz=timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str) and value:
        return value
    return None


def features_to_observations(
    features: list[dict[str, Any]],
    id_field: Optional[str] = None,
    date_field: Optional[str] = None,
) -> list[Observation]:
    observations: list[Observation] = []
    for index, feature in enumerate(features):
        geometry = feature.get("geometry")
        if not geometry:
            continue
        try:
            shape_ = shape(geometry)
        except Exception:
            continue
        if shape_.is_empty:
            continue
        point = shape_.representative_point()
        properties = feature.get("properties") or {}
        identifier = properties.get(id_field) if id_field else properties.get("OBJECTID")
        timestamp = _epoch_to_iso(properties.get(date_field)) if date_field else None
        observer = properties.get("observer") or properties.get("observer_name") or properties.get("enumerator")
        type_ = properties.get("type") or properties.get("land_use") or properties.get("condition")
        attributes = {
            key: value
            for key, value in properties.items()
            if isinstance(value, (str, int, float, bool, type(None)))
        }
        observations.append(Observation(
            id=str(identifier) if identifier is not None else f"arcgis-{index + 1}",
            lon=float(point.x),
            lat=float(point.y),
            timestamp=timestamp,
            observer=str(observer) if observer is not None else None,
            type=str(type_) if type_ is not None else None,
            attributes=attributes,
        ))
    return observations


def fetch_arcgis(config: dict[str, Any]) -> tuple[list[Observation], list[str]]:
    try:
        url = arcgis_query_url(
            config.get("url", ""),
            str(config.get("layer_id", "")),
            config.get("bbox") or [],
            config.get("where"),
            config.get("token"),
            int(config.get("limit", 2000)),
        )
    except (ConnectorError, TypeError, ValueError) as exc:
        return [], [str(exc)]

    try:
        payload = _safe_get_json(url)
    except UnsafeTarget:
        return [], ["This ArcGIS source is not a public address."]
    except Exception:  # noqa: BLE001 - do not make the failure a port-scan oracle
        return [], ["The ArcGIS source could not be reached."]

    if isinstance(payload, dict) and payload.get("error"):
        error = payload["error"]
        message = error.get("message", error) if isinstance(error, dict) else error
        return [], [f"ArcGIS error: {message}"]
    features = payload.get("features") if isinstance(payload, dict) else None
    if features is None:
        return [], ["The ArcGIS response had no features."]
    return features_to_observations(
        features,
        config.get("id_field"),
        config.get("date_field"),
    ), []

def fetch_kobo(config: dict[str, Any]) -> tuple[list[Observation], list[str]]:
    """Fetch KoboToolbox submissions and map them to observations.

    Kobo stores geopoints as `_geolocation: [lat, lon]` and the submission time
    as `_submission_time`; the survey fields are the rest. The bbox/date filters
    are applied here so the pipeline receives only the relevant records.
    """
    server = (config.get("server_url") or "").strip().rstrip("/")
    asset = (config.get("asset_uid") or "").strip()
    if not server or not asset:
        return [], ["A KoboToolbox server URL and asset UID are required."]

    url = f"{server}/api/v2/assets/{asset}/data/"
    params = {"format": "json", "limit": int(config.get("limit", 2000))}
    headers: dict[str, str] = {}
    token = config.get("token")
    if token:
        headers["Authorization"] = f"Token {token}"

    try:
        payload = _safe_get_json(url, params=params, headers=headers)
    except UnsafeTarget:
        return [], ["This KoboToolbox source is not a public address."]
    except Exception:  # noqa: BLE001 - do not make the failure a port-scan oracle
        return [], ["The KoboToolbox source could not be reached."]

    results = payload.get("results") if isinstance(payload, dict) else None
    if results is None:
        return [], ["The KoboToolbox response had no results."]

    bbox = config.get("bbox")
    start = (config.get("start") or "")[:10]
    end = (config.get("end") or "")[:10]
    type_field = config.get("type_field")
    observations: list[Observation] = []
    for index, submission in enumerate(results):
        if not isinstance(submission, dict):
            continue
        geo = submission.get("_geolocation")
        if not isinstance(geo, list) or len(geo) < 2:
            continue
        lat, lon = geo[0], geo[1]
        if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
            continue
        if isinstance(bbox, list) and len(bbox) == 4:
            if lon < bbox[0] or lon > bbox[2] or lat < bbox[1] or lat > bbox[3]:
                continue
        timestamp = submission.get("_submission_time")
        if not isinstance(timestamp, str) or not timestamp:
            timestamp = None
        if timestamp and start and timestamp[:10] < start:
            continue
        if timestamp and end and timestamp[:10] > end:
            continue
        attributes: dict[str, Any] = {
            key: value
            for key, value in submission.items()
            if isinstance(value, (str, int, float, bool, type(None)))
        }
        observations.append(Observation(
            id=str(submission.get("_id") or f"kobo-{index + 1}"),
            lon=float(lon),
            lat=float(lat),
            timestamp=timestamp,
            observer=str(submission.get("_submitted_by") or "") or None,
            type=str(submission.get(type_field) or "") if type_field else None,
            attributes=attributes,
        ))
    return observations, []


def fetch_earthranger(config: dict[str, Any]) -> tuple[list[Observation], list[str]]:
    """Fetch EarthRanger events and map them to observations.

    EarthRanger is the operations platform for many conservancies and wildlife
    authorities. Events carry a location, a time, an event type and a bag of
    event_values; those become the observation's type/attributes.
    """
    server = (config.get("server_url") or "").strip().rstrip("/")
    token = (config.get("token") or "").strip()
    if not server or not token:
        return [], ["An EarthRanger server URL and token are required."]

    params: dict[str, Any] = {"limit": int(config.get("limit", 1000))}
    if config.get("event_type"):
        params["event_type"] = config["event_type"]
    if config.get("bbox"):
        params["bbox"] = ",".join(str(value) for value in config["bbox"])
    if config.get("start"):
        params["start"] = config["start"]
    if config.get("end"):
        params["end"] = config["end"]
    headers = {"Authorization": f"Token {token}"}

    try:
        payload = _safe_get_json(f"{server}/api/v1/events/", params=params, headers=headers)
    except UnsafeTarget:
        return [], ["This EarthRanger source is not a public address."]
    except Exception:  # noqa: BLE001 - do not make the failure a port-scan oracle
        return [], ["The EarthRanger source could not be reached."]

    rows = payload.get("data") or payload.get("events") or payload.get("results") or []
    observations: list[Observation] = []
    for index, event in enumerate(rows):
        if not isinstance(event, dict):
            continue
        location = event.get("location") or {}
        if isinstance(location, dict):
            lat, lon = location.get("lat"), location.get("lon")
        elif isinstance(location, list) and len(location) >= 2:
            lat, lon = location[1], location[0]
        else:
            continue
        if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
            continue
        attributes: dict[str, Any] = {
            key: value
            for key, value in event.items()
            if isinstance(value, (str, int, float, bool, type(None)))
        }
        values = event.get("event_values")
        if isinstance(values, dict):
            attributes.update({
                key: value
                for key, value in values.items()
                if isinstance(value, (str, int, float, bool, type(None)))
            })
        observer = event.get("reported_by") or event.get("user")
        observations.append(Observation(
            id=str(event.get("id") or f"er-{index + 1}"),
            lon=float(lon),
            lat=float(lat),
            timestamp=event.get("time") or event.get("created_at"),
            observer=str(observer) if isinstance(observer, str) else None,
            type=event.get("event_type") or event.get("type"),
            attributes=attributes,
        ))
    return observations, []
