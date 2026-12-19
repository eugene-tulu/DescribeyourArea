"""Refresh one workspace project and record the difference."""

from __future__ import annotations

import asyncio
import os
from typing import Optional

import workspace


async def refresh_project(project_id: str) -> Optional[dict]:
    row = workspace.hydrate(workspace.raw_project(project_id))
    if not row:
        return None
    workspace.set_refresh_state(project_id, "running")
    try:
        import evidence
        import main

        product = (row.get("product")
                   or ((row.get("last_summary") or {}).get("rainfall") or {}).get("product")
                   or "chirps")
        datasets = ",".join(row.get("datasets") or [
            "dem", "landcover", "landcover_history", "ndvi", "rainfall",
        ])
        result = await main.generate_context(
            main.GeoJSONRequest(geojson=row["geojson"]),
            http_request=None,
            datasets=datasets,
            window_start=row.get("window_start"),
            window_end=row.get("window_end"),
            product=product,
        )
        summary = result.get("summary", result) if isinstance(result, dict) else {}
        summary = evidence.normalise_summary(summary, row.get("geojson") or {})
        previous = row.get("last_summary") or {}
        if previous.get("vegetation_series") and not summary.get("vegetation_series"):
            summary["vegetation_series"] = previous["vegetation_series"]
        if row.get("project_id"):
            import projects

            linked = projects.get(row["project_id"])
            if linked:
                projects.save_records(
                    row["project_id"], linked.records or [], summary,
                    field_file_name=linked.field_file_name,
                )
        updated = workspace.record_refresh(project_id, summary)
        if updated:
            changes = updated.get("last_digest") or []
            recipient = (updated.get("watch") or {}).get("email")
            if recipient:
                import notify
                base = os.environ.get("PUBLIC_APP_URL", "https://209.38.197.161")
                try:
                    if changes:
                        notify.send_email_to(
                            recipient,
                            f"[GeoContextualize] {updated.get('name')}: {len(changes)} change{'s' if len(changes) != 1 else ''}",
                            f"{updated.get('name')} ({updated.get('portfolio')})\n\n" +
                            "\n".join(f"• {line}" for line in changes) +
                            f"\n\nOpen the workspace: {base}/workspace",
                        )
                    else:
                        # All-clear is a deliverable too: silence reads as a
                        # broken watch, so a checked-and-clear cycle confirms
                        # itself instead of leaving the watcher to wonder.
                        checked = (updated.get("last_checked_at") or "")[:10]
                        notify.send_email_to(
                            recipient,
                            f"[GeoContextualize] {updated.get('name')}: checked, no changes",
                            f"{updated.get('name')} ({updated.get('portfolio')}) was re-read"
                            f"{f' on {checked}' if checked else ''} and no tracked indicator moved "
                            "past its review threshold.\n\n"
                            f"Open the workspace: {base}/workspace",
                        )
                except Exception:  # noqa: BLE001 - digest delivery must not fail the refresh
                    pass
        return updated
    except Exception as exc:  # noqa: BLE001 - record a failed refresh, do not kill the worker
        workspace.set_refresh_state(project_id, "failed", str(exc)[:300])
        return None


async def refresh_due(limit: int = 1) -> list[dict]:
    refreshed = []
    for row in workspace.due_watches(limit=limit):
        result = await refresh_project(row["id"])
        if result:
            refreshed.append(result)
    return refreshed


def refresh_due_sync(limit: int = 1) -> list[dict]:
    return asyncio.run(refresh_due(limit=limit))
