"""Reviewer-ready PDF for one baseline reading.

The report is composed from the same summary, boundary and field records as the
web reading and the reviewer page, not from a stray cache lookup. One state,
one set of numbers: the finding, confidence, limits, evidence register, field
observations and provenance all travel together.
"""

from __future__ import annotations

import datetime
import io
from typing import Any, Optional

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from xml.sax.saxutils import escape as _xml_escape

INK = colors.HexColor("#1A211D")
MUTED = colors.HexColor("#5A655F")
RULE = colors.HexColor("#D8D0BE")
SIGNAL = colors.HexColor("#1E4A31")
CYAN = SIGNAL
VOID = colors.HexColor("#173B26")
STRESSED = colors.HexColor("#9F3A26")
PAPER = colors.HexColor("#FCFAF4")


def _n(value: Any, digits: int = 1) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{value:,.{digits}f}"


def _e(value: Any) -> str:
    return _xml_escape(str(value if value is not None else ""))


def _classes(payload: Optional[dict]) -> list[tuple[str, float]]:
    classes = (payload or {}).get("classes") or {}
    return sorted(
        ((str(name), float(value)) for name, value in classes.items()
         if isinstance(value, (int, float))),
        key=lambda item: item[1], reverse=True,
    )


def _filter_series(rows: Optional[list], start: Optional[str], end: Optional[str]) -> list:
    rows = list(rows or [])
    if not start and not end:
        return rows
    lo = (start or "")[:7]
    hi = (end or "")[:7]
    out = []
    for row in rows:
        month = str((row or {}).get("month") or "")[:7]
        if not month:
            continue
        if lo and month < lo:
            continue
        if hi and month > hi:
            continue
        out.append(row)
    return out


def _rain_totals(rain: Optional[dict]) -> dict:
    # Cached series can arrive without a status; an explicit failure must not
    # be read as data.
    if not isinstance(rain, dict) or rain.get("status") in {"not_computed", "error", "failed"}:
        return {}
    rows = rain.get("series") or []
    if not rows:
        return {}
    total = sum(row.get("precip_mm") or 0 for row in rows)
    normal = sum(row.get("normal_mm") or 0 for row in rows)
    return {
        "total": total,
        "normal": normal,
        "months": len(rows),
        "anomaly_pct": ((total - normal) / normal * 100) if normal else None,
    }


def _veg_anomaly(veg: Optional[dict]) -> Optional[float]:
    rows = (veg or {}).get("series") or []
    values = [row.get("anomaly_pct") for row in rows[-12:]
              if isinstance(row.get("anomaly_pct"), (int, float))]
    return sum(values) / len(values) if values else None


def _flatten_geo(geometry: dict) -> list[list[tuple[float, float]]]:
    polygons = []
    if not geometry:
        return polygons
    if geometry.get("type") == "Feature":
        return _flatten_geo(geometry.get("geometry") or {})
    if geometry.get("type") == "FeatureCollection":
        for feature in geometry.get("features") or []:
            polygons += _flatten_geo(feature.get("geometry") or {})
        return polygons
    if geometry.get("type") == "Polygon":
        rings = geometry.get("coordinates") or []
    elif geometry.get("type") == "MultiPolygon":
        rings = [ring for polygon in geometry.get("coordinates") or [] for ring in polygon]
    else:
        return polygons
    for ring in rings:
        if ring:
            polygons.append([(float(point[0]), float(point[1])) for point in ring])
    return polygons


def _map_drawing(geometry: dict, width: float = 460, height: float = 170) -> Drawing:
    drawing = Drawing(width, height)
    drawing.add(Rect(0, 0, width, height, fillColor=colors.HexColor("#F4F0E6"), strokeColor=RULE))
    rings = _flatten_geo(geometry)
    if not rings:
        drawing.add(String(12, height / 2, "No boundary geometry stored for this reading", fillColor=MUTED))
        return drawing
    xs = [point[0] for ring in rings for point in ring]
    ys = [point[1] for ring in rings for point in ring]
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    pad = 16
    scale = min((width - pad * 2) / max(maxx - minx, 1e-9),
                (height - pad * 2 - 14) / max(maxy - miny, 1e-9))
    ox = (width - (maxx - minx) * scale) / 2
    oy = (height - (maxy - miny) * scale) / 2 + 8
    for ring in rings:
        points = []
        for lon, lat in ring:
            points.extend((ox + (lon - minx) * scale, oy + (lat - miny) * scale))
        if len(points) >= 6:
            drawing.add(Polygon(points, fillColor=colors.HexColor("#D9E2D5"),
                                strokeColor=SIGNAL, strokeWidth=1.6))
    drawing.add(String(12, 8, f"AOI bbox {minx:.4f}, {miny:.4f} → {maxx:.4f}, {maxy:.4f}",
                       fillColor=MUTED, fontSize=7))
    return drawing


def _line_chart(rows: list[dict], value_key: str, normal_key: str,
                title: str, unit: str, width: float = 460, height: float = 105) -> Drawing:
    drawing = Drawing(width, height)
    drawing.add(Rect(0, 0, width, height, fillColor=colors.white, strokeColor=RULE))
    drawing.add(String(8, height - 12, title, fillColor=INK, fontSize=8))
    if not rows:
        drawing.add(String(8, height / 2, "No series available", fillColor=MUTED, fontSize=8))
        return drawing
    left, right, bottom, top = 34, width - 8, 16, height - 22
    values = [row.get(value_key) for row in rows if isinstance(row.get(value_key), (int, float))]
    normals = [row.get(normal_key) for row in rows if isinstance(row.get(normal_key), (int, float))]
    if not values:
        drawing.add(String(8, height / 2, "No series available", fillColor=MUTED, fontSize=8))
        return drawing
    lo = min(0, min(values), min(normals) if normals else 0)
    hi = max(values + (normals or [])) or 1
    span = hi - lo or 1
    x = lambda index: left + (index / max(1, len(rows) - 1)) * (right - left)
    y = lambda value: bottom + (value - lo) / span * (top - bottom)
    for i in range(1, 4):
        gy = bottom + (top - bottom) * i / 4
        drawing.add(Line(left, gy, right, gy, strokeColor=colors.HexColor("#EEEAE0")))
    prev = None
    for index, row in enumerate(rows):
        value = row.get(value_key)
        if not isinstance(value, (int, float)):
            prev = None
            continue
        point = (x(index), y(value))
        if prev:
            drawing.add(Line(prev[0], prev[1], point[0], point[1], strokeColor=SIGNAL, strokeWidth=1.4))
        prev = point
    if normals:
        prev = None
        for index, row in enumerate(rows):
            value = row.get(normal_key)
            if not isinstance(value, (int, float)):
                prev = None
                continue
            point = (x(index), y(value))
            if prev:
                drawing.add(Line(prev[0], prev[1], point[0], point[1],
                                 strokeColor=colors.HexColor("#A8A08F"), strokeWidth=0.8))
            prev = point
    drawing.add(String(4, bottom - 2, f"{_n(lo, 0)}", fillColor=MUTED, fontSize=6))
    drawing.add(String(4, top - 4, f"{_n(hi, 0)} {unit}", fillColor=MUTED, fontSize=6))
    drawing.add(String(left, 4, str(rows[0].get("month", ""))[:7], fillColor=MUTED, fontSize=6))
    drawing.add(String(right - 34, 4, str(rows[-1].get("month", ""))[:7], fillColor=MUTED, fontSize=6))
    return drawing


def _resolution(payload: dict) -> str:
    metres = payload.get("resolution_m")
    if metres:
        return f"{metres:g} m"
    km = payload.get("resolution_km")
    if km:
        return f"{km * 1000:.0f} m" if km * 1000 < 1000 else f"{km:g} km"
    return "—"


def _doi_licence(key: str, payload: dict) -> tuple[str, str]:
    import registry

    product = registry.get(key)
    evidence = payload.get("evidence") if isinstance(payload.get("evidence"), dict) else {}
    doi = payload.get("doi") or evidence.get("doi") or (product.doi if product else None)
    licence = payload.get("license") or evidence.get("license") or (product.license if product else None)
    parts = [p for p in (doi, licence) if p]
    return (" · ".join(parts) if parts else "—", "")


def _grade(confidence: dict, label: str) -> tuple[str, str]:
    for row in (confidence or {}).get("rows") or []:
        if row.get("label") == label:
            reason = (row.get("reasons") or [""])[0]
            return str(row.get("grade") or "low"), str(reason or "")
    return "—", ""


def _finding_here(summary: dict, rain_totals: dict) -> str:
    dem = summary.get("dem") or {}
    landcover = summary.get("landcover") or {}
    parts = []
    classes = _classes(landcover)
    if classes:
        top = classes[0]
        second = f", with {classes[1][0].lower()} ({_n(classes[1][1], 1)}%)" if len(classes) > 1 else ""
        parts.append(f"Land cover is mostly {top[0].lower()} ({_n(top[1], 1)}%){second}"
                     + (f" in the {landcover.get('year')} classification." if landcover.get("year") else "."))
    if dem.get("mean") is not None:
        terrain = dem.get("terrain") or {}
        slope = f", mean slope {_n(terrain.get('slope_mean_deg'), 1)}°" if terrain.get("slope_mean_deg") is not None else ""
        parts.append(f"Mean elevation is {_n(dem.get('mean'), 0)} m{slope}"
                     + (f" ({str(dem.get('terrain_type')).lower()})." if dem.get("terrain_type") else "."))
    if rain_totals.get("months"):
        anomaly = rain_totals.get("anomaly_pct")
        parts.append(f"Rainfall totalled {_n(rain_totals['total'], 0)} mm across {rain_totals['months']} months"
                     + (f", {anomaly:+.1f}% against the stated normal." if anomaly is not None else "."))
    return " ".join(parts) or "No usable land-cover, elevation or rainfall result is in this reading; check the source statuses below."


def _finding_changed(change: dict, history: dict) -> str:
    if change.get("status") == "ok":
        transitions = change.get("transitions") or []
        text = (f"{_n(change.get('changed_pct'), 1)}% of analysis cells changed land-cover class between "
                f"{change.get('from_year')} and {change.get('to_year')} — about {_n(change.get('changed_area_km2'), 0)} km².")
        if transitions:
            first = transitions[0]
            text += (f" The largest transition is {str(first.get('from_label')).lower()} to "
                     f"{str(first.get('to_label')).lower()} ({_n(first.get('changed_pct'), 0)}% of changed cells).")
        return text + " Change is a cell-by-cell comparison of annual maps, not a causal attribution."
    series = history.get("series") or []
    if series:
        return (f"{len(series)} annual land-cover maps are available ({series[0].get('year')}–"
                f"{series[-1].get('year')}); the cell-by-cell change table is not in this reading.")
    return "A multi-year land-cover change table is not in this reading."


def _finding_confidence(confidence: dict) -> str:
    rows = (confidence or {}).get("rows") or []
    if not rows:
        return "Confidence rows were not returned; inspect the source statuses below."
    parts = []
    for row in rows:
        reason = str((row.get("reasons") or [""])[0] or "").rstrip(".")
        parts.append(f"{row.get('label')}: {row.get('grade')}" + (f" — {reason}" if reason else ""))
    return ". ".join(parts) + "."


def _finding_missing(summary: dict, rain_totals: dict, records: list, caveats: list[str]) -> str:
    missing = []
    checks = [
        ("Elevation", summary.get("dem")),
        ("Land cover", summary.get("landcover")),
        ("Vegetation", summary.get("ndvi")),
        ("Rainfall", summary.get("rainfall") or summary.get("chirps")),
        ("Land-cover history", summary.get("landcover_history")),
    ]
    for label, payload in checks:
        if not payload or payload.get("status") not in (None, "ok"):
            detail = ""
            if isinstance(payload, dict):
                detail = payload.get("error") or payload.get("message") or payload.get("reason") or ""
            missing.append(f"{label.lower()} ({payload.get('status') if isinstance(payload, dict) else 'not requested'}"
                           + (f": {detail}" if detail else "") + ")")
    if not rain_totals.get("months") and not any(item.startswith("rainfall") for item in missing):
        missing.append("rainfall (no months available in this window)")
    if not records:
        missing.append("field observations (none attached; land-cover agreement with the ground is untested)")
    else:
        missing.append(f"field data covers {len(records)} observation{'s' if len(records) != 1 else ''}, not the whole boundary")
    rain = summary.get("rainfall") or summary.get("chirps") or {}
    suspect = rain.get("suspect_months") or []
    if suspect:
        missing.append(f"{len(suspect)} rainfall month{'s' if len(suspect) != 1 else ''} flagged as suspect")
    missing.extend(str(item).rstrip(".") for item in caveats if item)
    return "; ".join(missing) + "." if missing else "No material gaps were recorded for this window."


def _evidence_rows(summary: dict, geometry: dict, confidence: dict, records: list, product: str) -> list[list[str]]:
    dem = summary.get("dem") or {}
    landcover = summary.get("landcover") or {}
    history = summary.get("landcover_history") or {}
    ndvi = summary.get("ndvi") or {}
    rain = summary.get("rainfall") or summary.get(product) or {}
    rows = []

    def add(dataset: str, payload: dict, conf_label: str, default_limit: str, source_fallback: str):
        grade, reason = _grade(confidence, conf_label)
        status = payload.get("status") if isinstance(payload, dict) else None
        if not payload:
            status_text = "not included"
        elif payload.get("error"):
            status_text = "error"
        elif status and status != "ok":
            status_text = str(status).replace("_", " ")
        else:
            status_text = "read"
        evidence = payload.get("evidence") if isinstance(payload.get("evidence"), dict) else {}
        source = (payload.get("source") or payload.get("source_collection")
                  or evidence.get("source") or source_fallback)
        doi = payload.get("doi") or evidence.get("doi")
        licence = (payload.get("licence") or payload.get("license")
                   or evidence.get("licence") or evidence.get("license"))
        if doi or licence:
            source = " · ".join(str(part) for part in (source, doi, licence) if part)
        limit = str(payload.get("warning") or payload.get("caveat") or payload.get("note") or default_limit)
        if isinstance(payload, dict):
            prelim = payload.get("preliminary_months") or []
            if prelim:
                limit = f"{limit} Includes {len(prelim)} preliminary CHIRPS v3 month{'s' if len(prelim) != 1 else ''} — provisional." .strip()
            fallback = payload.get("fallback") if isinstance(payload.get("fallback"), dict) else None
            if fallback and fallback.get("message"):
                limit = f"{limit} {fallback.get('message')}".strip()
        if reason and reason not in (limit, "Source returned a complete result for the selected window."):
            limit = f"{limit} {reason}".strip()
        window = payload.get("window") or payload.get("requested_window") or {}
        date_label = ""
        if isinstance(window, dict) and window.get("start"):
            date_label = f"{str(window.get('start'))[:10]} → {str(window.get('end') or '')[:10]}"
        elif payload.get("year"):
            date_label = str(payload.get("year"))
        rows.append([
            dataset, str(source), _resolution(payload) if payload else "—", date_label or "—",
            status_text, grade, limit,
        ])

    import evidence as _evidence

    analysis = summary.get("analysis") or {}
    area = analysis.get("area_km2")
    if not isinstance(area, (int, float)):
        area = _evidence.geodesic_area_km2(geometry)
    bbox_area = analysis.get("bbox_area_km2")
    contour = ""
    if isinstance(geometry, dict):
        coords = []
        for ring in _flatten_geo(geometry):
            coords.extend(ring)
        if coords:
            lons = [p[0] for p in coords]; lats = [p[1] for p in coords]
            contour = f"bbox {min(lons):.4f},{min(lats):.4f} → {max(lons):.4f},{max(lats):.4f}"
            if isinstance(bbox_area, (int, float)):
                contour += f" · bounding box {_n(bbox_area, 0)} km²"
    rows.append([
        "Boundary", "Customer outline", f"{_n(area, 1)} km²" if isinstance(area, (int, float)) else "—",
        contour or "—", "pinned", _grade(confidence, "Boundary")[0] or "—",
        _grade(confidence, "Boundary")[1] or "Polygon geodesic area; depends on the outline supplied; no cadastral or legal verification.",
    ])
    add("Elevation & terrain", dem, "Elevation", "30 m terrain smoothing; no ground survey.", "Copernicus DEM GLO-30 · 30 m")
    add("Land cover", landcover, "Land cover", "Annual classification; rangeland and shrub can be confused in dry seasons.", "Esri 10 m Land Cover")
    add("Land-cover history", history, "Land-cover history", "Class changes can reflect classifier drift; inspect the transition table.", "Esri 10 m annual series")
    add("Vegetation", ndvi, "Vegetation", "Cloud and composite gaps are flagged; coarse pixels may not represent small parcels.", "MODIS / Landsat / Sentinel-2")
    add("Rainfall", rain, "Rainfall", "Gridded product; coarser than the boundary. Anomaly is a landscape signal, not a site gauge.", "CHIRPS v3.0 / ERA5")
    rows.append([
        "Field observations",
        "Uploaded / connector" if records else "None attached",
        f"{len(records)} point{'s' if len(records) != 1 else ''}" if records else "—",
        "—" if not records else f"{min((str(r.get('timestamp') or '')[:10] for r in records if r.get('timestamp')), default='—')} → "
                                f"{max((str(r.get('timestamp') or '')[:10] for r in records if r.get('timestamp')), default='—')}",
        "joined" if records else "missing",
        "observed" if records else "unconfirmed",
        "Field points are samples; they do not prove the whole boundary." if records else "No field observations attached; ground agreement is untested.",
    ])
    return rows


def build_pack_pdf(summary: Optional[dict], *, geometry: Optional[dict] = None,
                   records: Optional[list[dict]] = None, label: Optional[str] = None,
                   file_name: Optional[str] = None, window_start: Optional[str] = None,
                   window_end: Optional[str] = None, cache_key: Optional[str] = None,
                   product: Optional[str] = None, app_version: Optional[str] = None,
                   draft: bool = False) -> bytes:
    """Compose the complete baseline pack from one summary and its field records.

    ``draft=True`` marks the free self-serve output: every page carries a DRAFT
    READING banner and watermark, and the cover says this is not a reviewed
    Baseline Pack. The paid Baseline Pack is built with ``draft=False``.
    """
    import evidence

    records = [row for row in (records or []) if isinstance(row, dict)]
    geometry = geometry or {}
    summary = evidence.normalise_summary(summary or {}, geometry)
    dem = summary.get("dem") or {}
    landcover = summary.get("landcover") or {}
    history = summary.get("landcover_history") or {}
    ndvi = summary.get("ndvi") or {}
    product = product or ((summary.get("rainfall") or {}).get("product")) or "rainfall"
    rain_payload = summary.get("rainfall") or summary.get(product) or {}
    rain_series = _filter_series(rain_payload.get("series") or [], window_start, window_end)
    rain = {**rain_payload, "series": rain_series} if rain_payload else {}
    veg_payload = summary.get("vegetation_series") or summary.get("vegetation") or {}
    veg_rows = _filter_series(veg_payload.get("series") or [], window_start, window_end)
    vegetation = {**veg_payload, "series": veg_rows} if veg_payload else {}
    change = history.get("change") or {}
    confidence = summary.get("confidence") or {}
    caveats = [str(c) for c in (summary.get("caveats") or []) if c]
    rain_totals = _rain_totals(rain)
    veg_anomaly = _veg_anomaly(vegetation)
    top_classes = _classes(landcover)
    top_class = top_classes[0] if top_classes else None

    admin = summary.get("admin") if isinstance(summary.get("admin"), dict) else {}
    fallback_label = " · ".join(str(p) for p in (admin.get("country") or summary.get("country"),
                                                   admin.get("admin1"), admin.get("admin2")) if p)
    display_label = (label or fallback_label or rain.get("label") or dem.get("label")
                     or landcover.get("label") or ndvi.get("label") or history.get("label")
                     or f"Study area {(cache_key or '')[:8]}")
    if not window_start or not window_end:
        months = rain_series or _filter_series(rain_payload.get("series") or [], None, None)
        if months:
            window_start = window_start or f"{months[0].get('month', '')}-01"
            window_end = window_end or f"{months[-1].get('month', '')}-28"
    window = f"{(window_start or '')[:10] or 'window not stated'} → {(window_end or '')[:10] or 'window not stated'}"

    styles = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
                           fontSize=23, leading=26, textColor=INK, spaceAfter=4, alignment=TA_LEFT)
    eyebrow = ParagraphStyle("Eyebrow", parent=styles["Normal"], fontName="Helvetica-Bold",
                             fontSize=8, leading=10, textColor=SIGNAL, spaceAfter=5)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontName="Helvetica",
                          fontSize=9.5, leading=14, textColor=INK, spaceAfter=6)
    small = ParagraphStyle("Small", parent=body, fontSize=7.8, leading=11, textColor=MUTED)
    heading = ParagraphStyle("Heading", parent=styles["Heading2"], fontName="Helvetica-Bold",
                             fontSize=13, leading=16, textColor=INK, spaceBefore=10, spaceAfter=5)
    subhead = ParagraphStyle("SubHead", parent=body, fontName="Helvetica-Bold", fontSize=10, leading=13, spaceAfter=1)
    cell = ParagraphStyle("Cell", parent=body, fontSize=7.4, leading=9.6, spaceAfter=0)
    cell_small = ParagraphStyle("CellSmall", parent=cell, fontSize=6.6, leading=8.4)
    cell_head = ParagraphStyle("CellHead", parent=cell, fontName="Helvetica-Bold",
                               fontSize=7.2, leading=9, textColor=colors.white)

    def table_style(header_bg=VOID, font_size=7.4) -> TableStyle:
        return TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), header_bg),
            ("GRID", (0, 0), (-1, -1), 0.35, RULE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAF7F0")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("FONTSIZE", (0, 1), (-1, -1), font_size),
        ])

    def footer(canvas, doc):
        canvas.saveState()
        if draft:
            canvas.saveState()
            try:
                canvas.setFillColor(colors.HexColor("#B4AA92"))
                canvas.setFillAlpha(0.12)
            except Exception:  # noqa: BLE001 - colour/alpha support varies
                pass
            canvas.setFont("Helvetica-Bold", 58)
            canvas.translate(A4[0] / 2, A4[1] / 2)
            canvas.rotate(38)
            canvas.drawCentredString(0, 0, "DRAFT READING")
            canvas.restoreState()
        canvas.setStrokeColor(RULE)
        canvas.line(18 * mm, 12 * mm, A4[0] - 18 * mm, 12 * mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 8 * mm,
                          "GeoContextualize · DRAFT READING — not a reviewed Baseline Pack" if draft
                          else "GeoContextualize · baseline evidence, not a certification")
        canvas.drawRightString(A4[0] - 18 * mm, 8 * mm, f"Page {doc.page}")
        canvas.restoreState()

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=18 * mm,
        title=(f"Draft reading - not a reviewed Baseline Pack · {display_label}" if draft
               else f"Baseline pack · {display_label}"),
        author="GeoContextualize",
        subject=("DRAFT READING - not a reviewed Baseline Pack" if draft
                 else "Human-checked Baseline Pack"),
    )
    story = [
        Paragraph("GEOCONTEXTUALIZE / DRAFT READING" if draft else "GEOCONTEXTUALIZE / BASELINE PACK", eyebrow),
        Paragraph("Draft reading" if draft else "Baseline pack", title),
        Paragraph(f"{_e(display_label)} · {_e(window)}"
                  + (f" · {len(records)} field observation{'s' if len(records) != 1 else ''}" if records else ""), small),
    ]
    if draft:
        story += [
            Spacer(1, 2 * mm),
            Paragraph(
                "<b>DRAFT READING — not a reviewed Baseline Pack.</b> This is the free self-serve output: "
                "not human-checked and carries no reviewer link. The $2,500 Baseline Pack is a human-checked, "
                "fixed-scope final pack with a final manifest and PDF, one revision round and Evidence Room onboarding.",
                small),
        ]
    story += [Spacer(1, 4 * mm)]

    # The four questions, in the same order as the web reading.
    story.append(Paragraph("The finding in four questions", heading))
    findings = [
        ("01 What is here", _finding_here(summary, rain_totals)),
        ("02 What changed", _finding_changed(change, history)),
        ("03 How confident we are", _finding_confidence(confidence)),
        ("04 What is missing", _finding_missing(summary, rain_totals, records, caveats)),
    ]
    for heading_text, text in findings:
        story.append(Paragraph(_e(heading_text), subhead))
        story.append(Paragraph(_e(text), body))

    if confidence.get("label"):
        story.append(Paragraph(
            f"<b>Verdict: {_e(confidence.get('label'))}.</b> This is not a certification, compliance verdict, "
            "legal advice or field verification. It records what the sources support and where they stop.", small))
        story.append(Spacer(1, 2 * mm))

    kpis = []
    if dem.get("mean") is not None:
        kpis.append(["Elevation", f"{_n(dem.get('mean'), 0)} m", dem.get("terrain_type") or "mean elevation"])
    terrain_products = dem.get("terrain") or {}
    if terrain_products.get("slope_mean_deg") is not None:
        kpis.append(["Slope", f"{_n(terrain_products.get('slope_mean_deg'), 1)}°",
                     f"p95 {_n(terrain_products.get('slope_p95_deg'), 1)}° · Horn gradient"])
        if terrain_products.get("aspect_dominant"):
            kpis.append(["Aspect", terrain_products.get("aspect_dominant") or "—",
                         f"{_n(terrain_products.get('aspect_dominant_pct'), 0)}% of sloped ground"])
        if terrain_products.get("ruggedness_mean_m") is not None:
            kpis.append(["Ruggedness", f"TRI {_n(terrain_products.get('ruggedness_mean_m'), 1)} m",
                         f"p95 {_n(terrain_products.get('ruggedness_p95_m'), 1)} m · Riley"])
    if top_class:
        kpis.append(["Land cover", top_class[0], f"{_n(top_class[1], 1)}% of the area" +
                     (f" · {landcover.get('year')}" if landcover.get("year") else "")])
    if ndvi.get("mean") is not None:
        kpis.append(["Vegetation", _n(ndvi.get("mean"), 2), "mean NDVI, 0–1 scale" +
                     (f" · {ndvi.get('sensor', {}).get('label')}" if isinstance(ndvi.get("sensor"), dict) and ndvi.get("sensor", {}).get("label") else "")])
    if rain_totals.get("months"):
        kpis.append(["Rainfall", f"{_n(rain_totals['total'], 0)} mm",
                     f"{rain_totals['months']} months · {_n(rain_totals.get('anomaly_pct'), 1)}% vs normal" if rain_totals.get("anomaly_pct") is not None else f"{rain_totals['months']} months"])
    kpis.append(["Field observations", str(len(records)), (file_name or "attached to this reading") if records else "none attached"])
    data = [[Paragraph("Indicator", cell_head), Paragraph("Value", cell_head), Paragraph("Context", cell_head)]]
    data += [[Paragraph(_e(a), cell), Paragraph(_e(b), cell), Paragraph(_e(c), cell)] for a, b, c in kpis]
    table = Table(data, colWidths=[34 * mm, 40 * mm, 100 * mm])
    table.setStyle(table_style())
    story += [Paragraph("Key figures", heading), table]

    story += [Paragraph("The study area", heading), _map_drawing(geometry), Spacer(1, 2 * mm)]

    signals = []
    if rain_totals.get("anomaly_pct") is not None:
        anomaly = rain_totals["anomaly_pct"]
        signals.append(f"Rainfall: {'drier' if anomaly <= -20 else 'wetter' if anomaly >= 20 else 'near normal'} "
                       f"({anomaly:+.1f}% vs the stated normal; bands at ±20%).")
    if veg_anomaly is not None:
        signals.append(f"Vegetation: {'below' if veg_anomaly <= -10 else 'above' if veg_anomaly >= 10 else 'near'} "
                       f"its own 12-month normal ({veg_anomaly:+.1f}% NDVI; bands at ±10%).")
    if change.get("status") == "ok":
        changed_pct = change.get("changed_pct") or 0
        signals.append(f"Land cover: {_n(changed_pct, 1)}% of cells changed "
                       f"{change.get('from_year')}–{change.get('to_year')} "
                       f"({'stable' if changed_pct <= 2 else 'moderate turnover' if changed_pct <= 10 else 'large turnover'}; bands at 2% and 10%).")
    if signals:
        story += [Paragraph("What this means", heading)]
        story += [Paragraph(f"• {_e(signal)}", body) for signal in signals]

    if change.get("status") == "ok":
        story += [Paragraph("Land-cover change", heading)]
        story += [Paragraph(
            f"{_n(change.get('changed_area_km2'), 0)} km² changed class between "
            f"{change.get('from_year')} and {change.get('to_year')}; "
            f"{_n(change.get('stable_pct'), 1)}% stayed in the same class. "
            "Change is a cell-by-cell comparison of annual maps, not a causal attribution.", body)]
        rows = [[Paragraph("Transition", cell_head), Paragraph("Area", cell_head), Paragraph("Share", cell_head)]]
        for row in (change.get("transitions") or [])[:6]:
            rows.append([
                Paragraph(f"{_e(row.get('from_label'))} → {_e(row.get('to_label'))}", cell),
                Paragraph(f"{_n(row.get('area_km2'), 0)} km²", cell),
                Paragraph(f"{_n(row.get('changed_pct'), 0)}%", cell),
            ])
        table = Table(rows, colWidths=[105 * mm, 35 * mm, 34 * mm])
        table.setStyle(table_style())
        story += [table]

    story += [Paragraph("Change over time", heading)]
    story += [_line_chart(rain_series, "precip_mm", "normal_mm", "Rainfall, mm", "mm"), Spacer(1, 2 * mm)]
    story += [_line_chart(veg_rows, "value", "normal", "Vegetation, NDVI", "NDVI"), Spacer(1, 2 * mm)]

    # Evidence register: source, resolution, date, status, confidence, limit.
    story += [Paragraph("Evidence register", heading)]
    evidence_rows = _evidence_rows(summary, geometry, confidence, records, product)
    header = ["Dataset", "Source & resolution", "Date / window", "Status", "Confidence", "Limit"]
    table_rows = [[Paragraph(h, cell_head) for h in header]]
    for row in evidence_rows:
        dataset, source, resolution_text, date_label, status_text, grade, limit = row
        source_text = f"{source}" + (f" · {resolution_text}" if resolution_text and resolution_text != "—" else "")
        table_rows.append([
            Paragraph(_e(dataset), cell_small),
            Paragraph(_e(source_text), cell_small),
            Paragraph(_e(date_label), cell_small),
            Paragraph(_e(status_text), cell_small),
            Paragraph(_e(grade), cell_small),
            Paragraph(_e(limit), cell_small),
        ])
    table = Table(table_rows, colWidths=[26 * mm, 45 * mm, 22 * mm, 17 * mm, 18 * mm, 46 * mm], repeatRows=1)
    table.setStyle(table_style())
    story += [table]

    # Field observations: the observation and the baseline in the same record.
    story += [Paragraph("Field observations", heading)]
    if records:
        story.append(Paragraph(
            f"{len(records)} observation{'s' if len(records) != 1 else ''}"
            + (f" from {_e(file_name)}" if file_name else "")
            + ". Coordinates are WGS84. Field points are samples, not a census.", small))
        story.append(Spacer(1, 2 * mm))
        fheader = ["ID", "Date", "Lon, lat", "Elev. m", "Land cover", "NDVI", "Rain mm", "Flags"]
        frows = [[Paragraph(h, cell_head) for h in fheader]]
        for row in records[:40]:
            flags = row.get("flags") or []
            if isinstance(flags, str):
                flags = [flags]
            lon = row.get("lon"); lat = row.get("lat")
            frows.append([
                Paragraph(_e(row.get("id") or "—"), cell_small),
                Paragraph(_e(str(row.get("timestamp") or "")[:10] or "—"), cell_small),
                Paragraph(_e(f"{float(lon):.4f}, {float(lat):.4f}" if isinstance(lon, (int, float)) and isinstance(lat, (int, float)) else "—"), cell_small),
                Paragraph(_e(_n(row.get("elevation_m"), 0)), cell_small),
                Paragraph(_e(row.get("landcover") or "—"), cell_small),
                Paragraph(_e(_n(row.get("ndvi"), 2)), cell_small),
                Paragraph(_e(_n(row.get("rainfall_mm"), 0)), cell_small),
                Paragraph(_e("; ".join(str(f) for f in flags) if flags else "ok"), cell_small),
            ])
        table = Table(frows, colWidths=[17 * mm, 17 * mm, 25 * mm, 14 * mm, 24 * mm, 12 * mm, 15 * mm, 50 * mm], repeatRows=1)
        table.setStyle(table_style())
        story += [table]
        if len(records) > 40:
            story.append(Paragraph(f"Showing the first 40 of {len(records)} observations. The full set is in the CSV/GeoJSON exports.", small))
    else:
        story.append(Paragraph(
            "No field observations are attached to this reading. Land-cover agreement with the ground is untested; "
            "the CSV/GeoJSON panel in the studio can attach points from CSV, GeoJSON, Kobo/ODK/Survey123, ArcGIS or EarthRanger.", body))

    # What it is not.
    story += [Paragraph("What this is not", heading)]
    for line in [
        "Not a certification, a compliance verdict or legal advice.",
        "Not a replacement for field verification, a VVB or your consultant.",
        "Not independent assurance; confidence grades describe fit for the stated sources and limits.",
        "Not a black-box score: the limits and missing evidence are named beside the figures.",
    ]:
        story.append(Paragraph(f"• {_e(line)}", small))

    # Provenance.
    manifest = None
    try:
        manifest = evidence._evidence_manifest(
            geometry, summary,
            datasets=sorted(k for k in ("dem", "landcover", "landcover_history", "ndvi", "rainfall", "chirps", "vegetation_series") if summary.get(k)),
            window={"start": (window_start or "")[:10], "end": (window_end or "")[:10]},
            app_version=app_version or ((summary.get("analysis") or {}).get("app_version")) or "unknown",
            extra={"status": "draft" if draft else "final"},
        )
        prov = (f"Generated {manifest.get('generated_at')} · app {manifest.get('application_version')}"
                + (f" · cache {cache_key}" if cache_key else "")
                + f" · status {manifest.get('status')}"
                + f" · boundary sha256 {manifest.get('boundary_sha256')}"
                + f" · summary sha256 {manifest.get('summary_sha256')}")
    except Exception:  # noqa: BLE001 - provenance must not stop the report
        prov = f"Generated {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}"
    story += [Paragraph("Provenance", heading), Paragraph(_e(prov), cell_small)]

    # Sources and licences: every public dataset named with attribution and terms.
    story += [Paragraph("Sources & licences", heading)]
    try:
        source_blocks = (manifest or {}).get("sources") or {}
        if source_blocks:
            for key, block in source_blocks.items():
                if not isinstance(block, dict):
                    continue
                reference = block.get("reference_period")
                standard = reference.get("standard") if isinstance(reference, dict) else reference
                line = " · ".join(str(part) for part in (
                    block.get("source") or key,
                    f"v{block.get('version')}" if block.get("version") else None,
                    block.get("licence") or block.get("license"),
                    block.get("doi"),
                    standard,
                ) if part)
                if block.get("attribution"):
                    line += f". {block['attribution']}"
                if block.get("preliminary_months"):
                    line += f" Preliminary months included: {len(block['preliminary_months'])}."
                story.append(Paragraph(f"• {_e(line)}", cell_small))
        else:
            story.append(Paragraph("No source blocks were recorded in this reading.", cell_small))
        story.append(Paragraph(
            "Dataset provenance does not imply endorsement by UCSB, the Climate Hazards Center, "
            "dynamical.org, Copernicus, ECMWF, Esri or NASA.", cell_small))
    except Exception:  # noqa: BLE001 - sources must not stop the report
        story.append(Paragraph("Sources & licences could not be assembled for this reading.", cell_small))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()


def build_pdf(cache_key: str, window_start: Optional[str] = None,
              window_end: Optional[str] = None, product: str = "rainfall",
              draft: bool = True) -> bytes:
    """Legacy cached-artefact report. New surfaces call build_pack_pdf directly."""
    import jobs
    import rainfall

    dem = jobs.read_artefact(cache_key, "dem") or {}
    landcover = jobs.read_artefact(cache_key, "landcover") or {}
    history = jobs.read_artefact(cache_key, "landcover_history") or {}
    ndvi = jobs.read_artefact(cache_key, "ndvi") or {}
    vegetation = jobs.read_artefact(cache_key, "vegetation_series") or {}
    rain = rainfall.read_cache(cache_key, product) or {}
    geometry = (dem.get("geometry") or landcover.get("geometry")
                or history.get("geometry") or ndvi.get("geometry") or {})
    summary = {
        "dem": dem or None,
        "landcover": landcover or None,
        "landcover_history": history or None,
        "ndvi": ndvi or None,
        "rainfall": rain or None,
        "vegetation_series": vegetation or None,
    }
    return build_pack_pdf(
        summary,
        geometry=geometry,
        label=(rain.get("label") or dem.get("label") or landcover.get("label")
               or ndvi.get("label") or history.get("label") or f"Study area {cache_key[:8]}"),
        window_start=window_start,
        window_end=window_end,
        cache_key=cache_key,
        product=product,
        draft=draft,
    )
