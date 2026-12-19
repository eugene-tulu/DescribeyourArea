"""Report-grade PDF for one reading.

This is deliberately composed from the same stored artefacts as the web
reading, not a screenshot. That keeps the report reproducible and keeps its
numbers from drifting away from the map. The PDF carries the finding, the
numbers, the land-cover transitions, the time series, and the source table.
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
from xml.sax.saxutils import escape as _xml_escape
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK = colors.HexColor("#111827")
MUTED = colors.HexColor("#64748b")
RULE = colors.HexColor("#d7dce5")
SIGNAL = colors.HexColor("#b9e84b")
CYAN = colors.HexColor("#0891b2")
VOID = colors.HexColor("#0b1020")
STRESSED = colors.HexColor("#b42318")


def _n(value: Any, digits: int = 1) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    return f"{value:,.{digits}f}"


def _classes(payload: Optional[dict]) -> list[tuple[str, float]]:
    classes = (payload or {}).get("classes") or {}
    return sorted(
        ((str(name), float(value)) for name, value in classes.items()
         if isinstance(value, (int, float))),
        key=lambda item: item[1], reverse=True,
    )


def _rain_totals(rain: Optional[dict]) -> dict:
    # Cached rainfall payloads carry a series but no status; requiring
    # status == "ok" made the PDF claim rainfall was missing while the chart
    # showed it. Accept a payload when it has months and is not an explicit
    # failure.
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


def _map_drawing(geometry: dict, width: float = 460, height: float = 190) -> Drawing:
    drawing = Drawing(width, height)
    drawing.add(Rect(0, 0, width, height, fillColor=colors.HexColor("#edf2f7"), strokeColor=RULE))
    rings = _flatten_geo(geometry)
    if not rings:
        drawing.add(String(12, height / 2, "No boundary geometry stored for this reading", fillColor=MUTED))
        return drawing
    xs = [point[0] for ring in rings for point in ring]
    ys = [point[1] for ring in rings for point in ring]
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    pad = 16
    scale = min((width - pad * 2) / max(maxx - minx, 1e-9),
                (height - pad * 2 - 16) / max(maxy - miny, 1e-9))
    ox = (width - (maxx - minx) * scale) / 2
    oy = (height - (maxy - miny) * scale) / 2 + 10
    for ring in rings:
        points = []
        for lon, lat in ring:
            points.extend((ox + (lon - minx) * scale, oy + (lat - miny) * scale))
        if len(points) >= 6:
            drawing.add(Polygon(points, fillColor=colors.HexColor("#d9f99d"),
                                strokeColor=VOID, strokeWidth=1.4))
    drawing.add(String(12, 8, f"AOI bbox {minx:.4f}, {miny:.4f} → {maxx:.4f}, {maxy:.4f}",
                       fillColor=MUTED, fontSize=7))
    return drawing


def _line_chart(rows: list[dict], value_key: str, normal_key: str,
                title: str, unit: str, width: float = 460, height: float = 115) -> Drawing:
    drawing = Drawing(width, height)
    drawing.add(Rect(0, 0, width, height, fillColor=colors.white, strokeColor=RULE))
    drawing.add(String(8, height - 13, title, fillColor=INK, fontSize=8))
    if not rows:
        drawing.add(String(8, height / 2, "No series available", fillColor=MUTED, fontSize=8))
        return drawing
    left, right, bottom, top = 34, width - 8, 18, height - 24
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
        drawing.add(Line(left, gy, right, gy, strokeColor=colors.HexColor("#eef2f7")))
    prev = None
    for index, row in enumerate(rows):
        value = row.get(value_key)
        if not isinstance(value, (int, float)):
            prev = None
            continue
        point = (x(index), y(value))
        if prev:
            drawing.add(Line(prev[0], prev[1], point[0], point[1], strokeColor=CYAN, strokeWidth=1.4))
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
                                 strokeColor=colors.HexColor("#94a3b8"), strokeWidth=0.8))
            prev = point
    drawing.add(String(4, bottom - 2, f"{_n(lo, 0)}", fillColor=MUTED, fontSize=6))
    drawing.add(String(4, top - 4, f"{_n(hi, 0)} {unit}", fillColor=MUTED, fontSize=6))
    drawing.add(String(left, 4, str(rows[0].get("month", ""))[:7], fillColor=MUTED, fontSize=6))
    drawing.add(String(right - 32, 4, str(rows[-1].get("month", ""))[:7], fillColor=MUTED, fontSize=6))
    return drawing


def _e(value: Any) -> str:
    """Escape a value before it reaches reportlab's mini-markup.

    Paragraph parses a subset of XML, so a site name containing ``<b`` made the
    whole report fail and an ``<img src=...>`` made the server fetch the URL --
    a blind SSRF in the PDF path. Dynamic values are text, not markup.
    """
    return _xml_escape(str(value if value is not None else ""))


def _resolution(payload: dict) -> str:
    """One unit, always metres below 1 km -- never a bare number or a mix."""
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


def build_pdf(cache_key: str, window_start: Optional[str] = None,
              window_end: Optional[str] = None, product: str = "rainfall") -> bytes:
    import jobs
    import rainfall

    dem = jobs.read_artefact(cache_key, "dem") or {}
    landcover = jobs.read_artefact(cache_key, "landcover") or {}
    history = jobs.read_artefact(cache_key, "landcover_history") or {}
    ndvi = jobs.read_artefact(cache_key, "ndvi") or {}
    vegetation = jobs.read_artefact(cache_key, "vegetation_series") or {}
    rain = rainfall.read_cache(cache_key, product) or {}
    change = history.get("change") or {}
    rain_totals = _rain_totals(rain)
    top_classes = _classes(landcover)
    top_class = top_classes[0] if top_classes else None
    veg_anomaly = _veg_anomaly(vegetation)
    label = (rain.get("label") or dem.get("label") or landcover.get("label")
             or ndvi.get("label") or history.get("label") or "")
    display_label = label or f"Study area {cache_key[:8]}"
    geometry = (dem.get("geometry") or landcover.get("geometry")
                or history.get("geometry") or ndvi.get("geometry") or {})
    window = f"{(window_start or '')[:10]} → {(window_end or '')[:10]}"

    prose = []
    if dem.get("mean") is not None:
        terrain = dem.get("terrain_type")
        prose.append(f"Elevation averages {_n(dem.get('mean'), 0)} m"
                     + (f" and the terrain is {terrain.lower()}" if terrain else "") + ".")
    if top_class:
        second = f", with {top_classes[1][0].lower()} ({_n(top_classes[1][1], 0)}%)" if len(top_classes) > 1 else ""
        prose.append(f"Land cover is mostly {top_class[0].lower()} ({_n(top_class[1], 1)}%){second}.")
    if ndvi.get("mean") is not None:
        prose.append(f"NDVI averaged {_n(ndvi.get('mean'), 2)} on a 0–1 scale.")
    if rain_totals.get("months"):
        anomaly = rain_totals.get("anomaly_pct")
        prose.append(f"Rainfall was {_n(rain_totals['total'], 0)} mm over {rain_totals['months']} months"
                     + (f", {anomaly:+.1f}% against the 1991–2020 normal." if anomaly is not None else "."))

    styles = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
                           fontSize=22, leading=26, textColor=INK, spaceAfter=4, alignment=TA_LEFT)
    eyebrow = ParagraphStyle("Eyebrow", parent=styles["Normal"], fontName="Helvetica-Bold",
                             fontSize=8, leading=10, textColor=CYAN, spaceAfter=5)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontName="Helvetica",
                          fontSize=9.5, leading=14, textColor=INK, spaceAfter=8)
    small = ParagraphStyle("Small", parent=body, fontSize=8, leading=11, textColor=MUTED)
    heading = ParagraphStyle("Heading", parent=styles["Heading2"], fontName="Helvetica-Bold",
                             fontSize=13, leading=16, textColor=INK, spaceBefore=12, spaceAfter=6)
    cell = ParagraphStyle("Cell", parent=body, fontSize=8, leading=10, spaceAfter=0)
    cell_head = ParagraphStyle("CellHead", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(RULE)
        canvas.line(18 * mm, 12 * mm, A4[0] - 18 * mm, 12 * mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 8 * mm,
                          "GeoContextualize · baseline evidence, not a certification")
        canvas.drawRightString(A4[0] - 18 * mm, 8 * mm, f"Page {doc.page}")
        canvas.restoreState()

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm,
                            title=f"Baseline pack · {display_label}", author="GeoContextualize")
    story = [
        Paragraph("GEOCONTEXTUALIZE / BASELINE PACK", eyebrow),
        Paragraph("Baseline pack", title),
        Paragraph(f"{_e(display_label)} · {_e(window)}", small),
        Spacer(1, 4 * mm),
        Paragraph(_e(" ".join(prose))
                  or "The values available for this area are in the tables below; some sources returned no usable result.",
                  body),
    ]
    missing = []
    if not dem or dem.get("status") not in (None, "ok"):
        missing.append("elevation")
    if not landcover or landcover.get("status") not in (None, "ok"):
        missing.append("land cover")
    if not rain_totals.get("months"):
        missing.append("rainfall")
    if missing:
        story.append(Paragraph(
            f"Incomplete pack: no usable result yet for {', '.join(missing)}. "
            "Re-download this report after the reading completes.", body))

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
        kpis.append(["Land cover", top_class[0], f"{_n(top_class[1], 1)}% of the area"])
    if ndvi.get("mean") is not None:
        kpis.append(["Vegetation", _n(ndvi.get("mean"), 2), "mean NDVI, 0–1 scale"])
    if rain_totals.get("months"):
        kpis.append(["Rainfall", f"{_n(rain_totals['total'], 0)} mm",
                     f"{rain_totals['months']} months · {_n(rain_totals.get('anomaly_pct'), 1)}% vs normal"])
    if kpis:
        data = [[Paragraph("Indicator", cell_head), Paragraph("Value", cell_head), Paragraph("Context", cell_head)]]
        data += [[Paragraph(_e(a), cell), Paragraph(_e(b), cell), Paragraph(_e(c), cell)] for a, b, c in kpis]
        table = Table(data, colWidths=[42 * mm, 38 * mm, 82 * mm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), VOID),
            ("GRID", (0, 0), (-1, -1), 0.4, RULE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story += [Spacer(1, 3 * mm), table]

    story += [Paragraph("The study area", heading), _map_drawing(geometry), Spacer(1, 3 * mm)]

    signals = []
    if rain_totals.get("anomaly_pct") is not None:
        anomaly = rain_totals["anomaly_pct"]
        signals.append(f"Rainfall: {'drier' if anomaly <= -20 else 'wetter' if anomaly >= 20 else 'near normal'} "
                       f"({anomaly:+.1f}% vs the 1991–2020 normal; bands at ±20%).")
    if veg_anomaly is not None:
        signals.append(f"Vegetation: {'below' if veg_anomaly <= -10 else 'above' if veg_anomaly >= 10 else 'near'} "
                       f"its own 12-month normal ({veg_anomaly:+.1f}% NDVI; bands at ±10%).")
    if change.get("status") == "ok":
        signals.append(f"Land cover: {_n(change.get('changed_pct'), 1)}% of cells changed "
                       f"{change.get('from_year')}–{change.get('to_year')} "
                       f"({'stable' if change.get('changed_pct', 0) <= 2 else 'moderate turnover' if change.get('changed_pct', 0) <= 10 else 'large turnover'}; bands at 2% and 10%).")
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
        table = Table(rows, colWidths=[95 * mm, 35 * mm, 32 * mm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), VOID), ("GRID", (0, 0), (-1, -1), 0.4, RULE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story += [table]

    story += [Paragraph("Change over time", heading)]
    rain_rows = rain.get("series") or []
    veg_rows = vegetation.get("series") or []
    story += [_line_chart(rain_rows, "precip_mm", "normal_mm", "Rainfall, mm", "mm"), Spacer(1, 2 * mm)]
    story += [_line_chart(veg_rows, "value", "normal", "Vegetation, NDVI", "NDVI"), Spacer(1, 3 * mm)]

    evidence = [[Paragraph("Source", cell_head), Paragraph("Resolution", cell_head),
                 Paragraph("DOI / licence", cell_head), Paragraph("Method / notes", cell_head)]]
    for key, payload in (("dem", dem), ("landcover", landcover), ("landcover_history", history),
                         ("ndvi", ndvi), ("vegetation_series", vegetation), (product, rain)):
        if not payload:
            continue
        doi_licence, _ = _doi_licence(key, payload)
        evidence.append([
            Paragraph(_e(payload.get("source") or payload.get("source_collection") or "—"), cell),
            Paragraph(_e(_resolution(payload)), cell),
            Paragraph(_e(doi_licence), cell),
            Paragraph(_e(payload.get("warning") or payload.get("caveat") or payload.get("note") or ""), cell),
        ])
    if len(evidence) > 1:
        story += [Paragraph("Evidence and method", heading)]
        table = Table(evidence, colWidths=[54 * mm, 24 * mm, 38 * mm, 46 * mm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), VOID), ("GRID", (0, 0), (-1, -1), 0.4, RULE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story += [table]

    caveats: list[str] = []
    for payload in (dem, landcover, history, ndvi, vegetation, rain):
        if not payload:
            continue
        for note in list(payload.get("caveats") or []):
            if note not in caveats:
                caveats.append(str(note))
        for field in ("warning", "caveat"):
            value = payload.get(field)
            if value and str(value) not in caveats:
                caveats.append(str(value))
    if caveats:
        story += [Paragraph("Evidence notes", heading)]
        story += [Paragraph(f"• {_e(c)}", small) for c in caveats[:12]]

    written = sorted(str(p.get("_artefact_written_at")) for p in
                     (dem, landcover, history, ndvi, vegetation, rain)
                     if p and p.get("_artefact_written_at"))
    as_of = (f"Artefacts written {written[0][:10]}"
             + (f" to {written[-1][:10]}" if len(written) > 1 and written[-1][:10] != written[0][:10] else "")
             + ". ") if written else ""
    story += [Spacer(1, 6 * mm), Paragraph(
        f"Generated {datetime.date.today().isoformat()} from cached artifacts for {cache_key}. "
        f"{as_of}"
        "The report describes the selected datasets and window; it is not a certification or a causal attribution.",
        small)]

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
