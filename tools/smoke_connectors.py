"""Live smoke check for the field-data connectors.

Unit tests mock the HTTP layer; this script proves the fetchers against real
services. It is deliberately boring: for each configured source it prints
only the observation count and any error strings -- never payload contents
or credentials.

Configure any subset via environment (skip the rest):

  SMOKE_ARCGIS_URL      full layer query base URL (…/FeatureServer/0)
  SMOKE_ARCGIS_LAYER    layer id (default 0)
  SMOKE_ARCGIS_TOKEN    optional token
  SMOKE_KOBO_SERVER     e.g. https://kf.kobotoolbox.org
  SMOKE_KOBO_ASSET      asset UID
  SMOKE_KOBO_TOKEN      API token
  SMOKE_EARTHRANGER_URL base URL, e.g. https://example.pamdas.org
  SMOKE_EARTHRANGER_TOKEN  auth token

Usage:  python tools/smoke_connectors.py
Exit:   0 when every configured source returned observations without errors,
        1 otherwise (or when nothing is configured).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import connectors  # noqa: E402


def main() -> int:
    checks = []

    arcgis_url = os.getenv("SMOKE_ARCGIS_URL")
    if arcgis_url:
        observations, errors = connectors.fetch_arcgis({
            "url": arcgis_url,
            "layer_id": os.getenv("SMOKE_ARCGIS_LAYER", "0"),
            "token": os.getenv("SMOKE_ARCGIS_TOKEN"),
            "limit": 5,
        })
        checks.append(("arcgis", observations, errors))

    kobo_server = os.getenv("SMOKE_KOBO_SERVER")
    kobo_asset = os.getenv("SMOKE_KOBO_ASSET")
    if kobo_server and kobo_asset:
        observations, errors = connectors.fetch_kobo({
            "server_url": kobo_server,
            "asset_uid": kobo_asset,
            "token": os.getenv("SMOKE_KOBO_TOKEN"),
            "limit": 5,
        })
        checks.append(("kobo", observations, errors))

    earthranger_url = os.getenv("SMOKE_EARTHRANGER_URL")
    if earthranger_url:
        observations, errors = connectors.fetch_earthranger({
            "server_url": earthranger_url,
            "token": os.getenv("SMOKE_EARTHRANGER_TOKEN"),
            "limit": 5,
        })
        checks.append(("earthranger", observations, errors))

    if not checks:
        print("nothing configured: set SMOKE_ARCGIS_URL, SMOKE_KOBO_* or SMOKE_EARTHRANGER_URL")
        return 1

    failed = False
    for name, observations, errors in checks:
        status = "ok" if observations and not errors else "FAIL"
        failed = failed or status == "FAIL"
        print(f"{name}: {status} observations={len(observations)} errors={errors or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
