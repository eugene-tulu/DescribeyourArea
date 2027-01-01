"""One-page briefs for client hand-offs.

Two outputs share one layout engine:

* ``location`` — a white-label sales/landowner location brief built from the
  Place Context summary (amenities, access, provenance).
* ``landowner`` — a plain-language page for a landowner joining a joint venture.

They deliberately carry no GeoContextualize branding when a brand block is
supplied. The evidence pack remains the reviewer-facing document; these briefs
are the conversation-facing ones.
"""

from __future__ import annotations

import datetime
import io
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from xml.sax.saxutils import escape

DEFAULT_ACCENT = "#1E4A31"
INK = colors.HexColor("#1A211D")
MUTED = colors.HexColor("#5A655F")
RULE = colors.HexColor("#D8D0BE")
PAPER = colors.HexColor("#FCFAF4")


def _esc(value: Any) -> str:
    return escape(str(value if value is not None else ""))


def _color(value: Any, fallback: str = DEFAULT_ACCENT) -> colors.Color:
    text = str(value or fallback).strip()
    if not (text.startswith("#") and len(text) in {4, 7}):
        text = fallback
    try:
        return colors.HexColor(text)
    except Exception:
        return colors.HexColor(fallback)


def _brand(brand: dict | None) -> dict:
    brand = brand or {}
    return {
        "name": str(brand.get("name") or "GeoContextualize"),
        "accent": _color(brand.get("accent")),
        "footer": str(brand.get("footer") or ""),
    }


def _styles(accent: colors.Color) -> dict:
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle(
            "Kicker", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=7.5, leading=10, textColor=accent, spaceAfter=2,
        ),
        "title": ParagraphStyle(
            "Title", parent=base["Heading1"], fontName="Helvetica-Bold",
            fontSize=22, leading=26, textColor=INK, spaceAfter=5,
        ),
        "lede": ParagraphStyle(
            "Lede", parent=base["Normal"], fontName="Helvetica",
            fontSize=10.5, leading=15, textColor=MUTED, spaceAfter=10,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=11, leading=14, textColor=INK, spaceBefore=10, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.5, leading=13.5, textColor=INK, spaceAfter=4,
        ),
        "small": ParagraphStyle(
            "Small", parent=base["Normal"], fontName="Helvetica",
            fontSize=7.5, leading=10.5, textColor=MUTED,
        ),
        "cell": ParagraphStyle(
            "Cell", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.5, leading=11, textColor=INK,
        ),
        "cellbold": ParagraphStyle(
            "CellBold", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=8.5, leading=11, textColor=INK,
        ),
    }


def _header_footer(accent: colors.Color, brand: dict, label: str, prepared_for: str):
    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(accent)
        canvas.rect(0, A4[1] - 11 * mm, A4[0], 2.4 * mm, stroke=0, fill=1)
        canvas.setFont("Helvetica-Bold", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, A4[1] - 18 * mm, brand["name"].upper())
        canvas.drawRightString(A4[0] - 18 * mm, A4[1] - 18 * mm, label.upper())
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.5)
        canvas.line(18 * mm, 17 * mm, A4[0] - 18 * mm, 17 * mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        footer = brand["footer"] or f"Prepared for {prepared_for} · {datetime.date.today().isoformat()}"
        canvas.drawString(18 * mm, 12.5 * mm, footer[:150])
        canvas.drawRightString(A4[0] - 18 * mm, 12.5 * mm, f"{doc.page}")
        canvas.restoreState()

    return on_page


def _doc() -> SimpleDocTemplate:
    return SimpleDocTemplate(
        io.BytesIO(),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=27 * mm,
        bottomMargin=24 * mm,
        title="Brief",
        author="",
    )


def _finish(doc: SimpleDocTemplate) -> bytes:
    doc.build(_finish.story, onFirstPage=_finish.on_page, onLaterPages=_finish.on_page)
    return doc.filename.getvalue() if hasattr(doc, "filename") else doc._filename.getvalue()


def _build(story: list, on_page, title: str) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=27 * mm,
        bottomMargin=24 * mm,
        title=title,
        author="",
    )
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return buffer.getvalue()


def _metric_table(metrics: list[tuple[str, str, str]], s: dict, accent: colors.Color) -> Table:
    cells = []
    for label, value, note in metrics[:4]:
        cells.append(
            Paragraph(
                f"<font size=7 color='#5A655F'>{_esc(label).upper()}</font><br/>"
                f"<font size=14 color='#1A211D'><b>{_esc(value)}</b></font><br/>"
                f"<font size=7 color='#5A655F'>{_esc(note)}</font>",
                s["body"],
            )
        )
    while len(cells) < 4:
        cells.append("")
    table = Table([cells], colWidths=[(A4[0] - 36 * mm) / 4] * 4)
    table.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.4, RULE),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, RULE),
        ("BACKGROUND", (0, 0), (-1, -1), PAPER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


def build_location_brief_pdf(
    context: dict,
    *,
    brand: dict | None = None,
    prepared_for: str = "your team",
    title: str | None = None,
) -> bytes:
    brand_info = _brand(brand)
    accent = brand_info["accent"]
    s = _styles(accent)
    summary = (context or {}).get("summary") or {}
    groups = summary.get("groups") or {}
    access = summary.get("access") or {}
    source = (context or {}).get("source") or {}

    story: list = []
    story.append(Paragraph("LOCATION BRIEF", s["kicker"]))
    story.append(Paragraph(_esc(title or "What is around this land"), s["title"]))
    story.append(Paragraph(
        "Mapped amenities and road access around the project boundary, with source, "
        "release and limits stated. This is place context, not a planning or legal opinion.",
        s["lede"],
    ))

    metrics = []
    nearest_road = access.get("nearest_major_road") or {}
    metrics.append((
        "Nearest major road",
        f"{nearest_road.get('distance_km', '—')} km" if nearest_road else "—",
        (nearest_road.get("class") or "no major road found").title(),
    ))
    for key in ("education", "healthcare", "retail", "recreation"):
        group = groups.get(key) or {}
        bands = group.get("bands") or {}
        nearest = (group.get("nearest") or [{}])[0]
        metrics.append((
            group.get("label") or key.replace("_", " ").title(),
            f"{group.get('count', 0)}",
            f"{nearest.get('name')} at {nearest.get('distance_km')} km" if nearest.get("name") else "none mapped in the window",
        ))
    story.append(_metric_table(metrics, s, accent))
    story.append(Spacer(1, 7 * mm))

    header = [
        Paragraph("Category", s["cellbold"]),
        Paragraph("Inside", s["cellbold"]),
    ] + [Paragraph(f"{band} km", s["cellbold"]) for band in context.get("bands_km", [2, 5, 10])] + [
        Paragraph("Nearest examples", s["cellbold"]),
    ]
    rows = [header]
    for key, group in groups.items():
        bands = group.get("bands") or {}
        nearest = group.get("nearest") or []
        names = ", ".join(
            f"{item.get('name') or 'unnamed'} ({item.get('distance_km')} km)" for item in nearest[:2]
        ) or "—"
        rows.append([
            Paragraph(_esc(group.get("label") or key), s["cell"]),
            Paragraph(str(group.get("within_boundary", 0)), s["cell"]),
            *[Paragraph(str(bands.get(str(band), 0)), s["cell"]) for band in context.get("bands_km", [2, 5, 10])],
            Paragraph(_esc(names), s["cell"]),
        ])
    table = Table(
        rows,
        colWidths=[32 * mm, 14 * mm] + [14 * mm] * len(context.get("bands_km", [2, 5, 10])) + [60 * mm],
        repeatRows=1,
    )
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PAPER),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, accent),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(table)
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("Access", s["h2"]))
    road_class = nearest_road.get("class") if nearest_road else None
    access_text = (
        f"Nearest major road: {nearest_road.get('distance_km')} km ({road_class}). "
        f"Major-road length in the window: {access.get('major_road_km_within_5km', 0)} km within 5 km, "
        f"{access.get('major_road_km_within_10km', 0)} km within 10 km."
        if nearest_road else "No major road was found in the query window at this release."
    )
    story.append(Paragraph(_esc(access_text), s["body"]))

    story.append(Paragraph("How to read this", s["h2"]))
    for line in (context or {}).get("limits") or []:
        story.append(Paragraph(f"• {_esc(line)}", s["body"]))
    if not context.get("available", True):
        story.append(Paragraph(
            "The remote Overture query did not complete for this run. Treat this brief as incomplete.",
            s["body"],
        ))

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(
        f"Source: Overture Maps Places and Transportation, release {_esc(source.get('places', {}).get('release') or '—')}. "
        "Places: CDLA-Permissive-2.0 / Apache-2.0, © Overture Maps Foundation. "
        "Transportation: ODbL, © Overture Maps Foundation and OpenStreetMap contributors. "
        "Distances are straight-line, from the project boundary in a local projection.",
        s["small"],
    ))
    return _build(story, _header_footer(accent, brand_info, "Location Brief", prepared_for), title or "Location Brief")


def _first_number(mapping: dict, keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def build_landowner_brief_pdf(
    summary: dict,
    *,
    brand: dict | None = None,
    prepared_for: str = "the landowner",
    title: str | None = None,
    area_ha: float | None = None,
    site_name: str | None = None,
) -> bytes:
    """Plain-language one-pager: what the land supports and what is still unknown."""
    brand_info = _brand(brand)
    accent = brand_info["accent"]
    s = _styles(accent)
    summary = summary or {}

    story: list = []
    story.append(Paragraph("LAND BRIEF", s["kicker"]))
    story.append(Paragraph(_esc(title or ("What this land supports" if not site_name else site_name)), s["title"]))
    story.append(Paragraph(
        "A short, plain-language summary of what the evidence shows about this land, "
        "and what is still uncertain. It is not a valuation, a title opinion or a permit.",
        s["lede"],
    ))

    dem = summary.get("dem") or {}
    landcover = summary.get("landcover") or {}
    ndvi = summary.get("ndvi") or {}
    confidence = summary.get("confidence") or {}
    metrics: list[tuple[str, str, str]] = []
    if area_ha:
        metrics.append(("Land area", f"{area_ha:,.0f} ha", "from the submitted boundary"))
    if dem.get("terrain_type"):
        metrics.append((
            "Terrain",
            str(dem.get("terrain_type")),
            f"elevation range {dem.get('robust_range_m', '—')} m" if dem.get("robust_range_m") else "from the elevation model",
        ))
    if landcover.get("dominant_class"):
        metrics.append((
            "Ground cover",
            str(landcover.get("dominant_class")),
            f"{landcover.get('dominant_percentage', '—')}% of mapped area",
        ))
    if isinstance(ndvi.get("mean"), (int, float)):
        metrics.append(("Vegetation", f"{ndvi['mean']:.2f}", "average greenness index (0–1)"))
    story.append(_metric_table(metrics, s, accent))
    story.append(Spacer(1, 6 * mm))

    story.append(Paragraph("What the evidence says", s["h2"]))
    bullets = []
    if dem.get("terrain_type"):
        bullets.append(
            f"The land is {dem.get('terrain_type')}, with most elevations between "
            f"{dem.get('p05', '—')} and {dem.get('p95', '—')} m."
        )
    classes = landcover.get("classes") or {}
    if classes:
        top = sorted(classes.items(), key=lambda item: item[1], reverse=True)[:3]
        bullets.append(
            "The main mapped land-cover types are " +
            ", ".join(f"{name} ({value}%)" for name, value in top) + "."
        )
    if isinstance(ndvi.get("mean"), (int, float)):
        bullets.append(
            f"Vegetation greenness averages {ndvi['mean']:.2f} across the valid pixels ({ndvi.get('scene_count', '—')} scenes)."
        )
    if not bullets:
        bullets.append("The full reading is still being assembled; see the evidence pack for the complete fields.")
    for line in bullets:
        story.append(Paragraph(f"• {_esc(line)}", s["body"]))

    story.append(Paragraph("What we do not know yet", s["h2"]))
    rows = (confidence.get("rows") or [])
    graded = [row for row in rows if row.get("label")]
    if graded:
        for row in graded:
            reasons = "; ".join(row.get("reasons") or [])
            story.append(Paragraph(
                f"• <b>{_esc(row.get('label'))}</b> — {_esc(row.get('grade', 'unrated')).upper()}. {_esc(reasons)}",
                s["body"],
            ))
    else:
        story.append(Paragraph(
            "• Title, planning, geo-technical conditions and valuation are outside this brief and must be checked by your advisers.",
            s["body"],
        ))

    story.append(Paragraph("What happens next", s["h2"]))
    story.append(Paragraph(
        "The full evidence pack records every source, date and limit. Anything marked as missing "
        "should be confirmed by the relevant professional before it is relied on. This brief does not "
        "commit you or the project to anything.",
        s["body"],
    ))

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(
        "Prepared from the same reading and evidence register as the full pack. "
        "Public Earth-observation data; see the evidence pack for the source register and licences.",
        s["small"],
    ))
    return _build(story, _header_footer(accent, brand_info, "Land Brief", prepared_for), title or "Land Brief")


def build_brief_pdf(kind: str, payload: dict, *, brand: dict | None = None, meta: dict | None = None) -> bytes:
    meta = meta or {}
    if kind in {"location", "location_brief"}:
        return build_location_brief_pdf(
            payload,
            brand=brand,
            prepared_for=str(meta.get("prepared_for") or "your team"),
            title=meta.get("title"),
        )
    if kind in {"landowner", "landowner_brief", "land"}:
        return build_landowner_brief_pdf(
            payload,
            brand=brand,
            prepared_for=str(meta.get("prepared_for") or "the landowner"),
            title=meta.get("title"),
            area_ha=meta.get("area_ha"),
            site_name=meta.get("site_name"),
        )
    raise ValueError("kind must be 'location' or 'landowner'")
