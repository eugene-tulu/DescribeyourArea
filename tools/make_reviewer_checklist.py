#!/usr/bin/env python3
"""Generate the Reviewer's Baseline Checklist lead magnet (PDF)."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUT = Path(__file__).resolve().parents[1] / "client" / "public" / "lead-magnet" / "reviewer-baseline-checklist.pdf"

INK = colors.HexColor("#17211c")
MUTED = colors.HexColor("#5b665e")
RULE = colors.HexColor("#c9c1ae")
SHEET = colors.HexColor("#f4f0e6")
GREEN = colors.HexColor("#2f6b4f")
OCHRE = colors.HexColor("#a9752c")


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=27,
            leading=31, textColor=INK, alignment=TA_LEFT, spaceAfter=8,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", parent=base["BodyText"], fontName="Helvetica", fontSize=13,
            leading=18, textColor=MUTED, spaceAfter=10,
        ),
        "h1": ParagraphStyle(
            "h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=18,
            leading=22, textColor=INK, spaceBefore=14, spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=12.5,
            leading=16, textColor=GREEN, spaceBefore=10, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body", parent=base["BodyText"], fontName="Helvetica", fontSize=9.6,
            leading=13.2, textColor=INK, spaceAfter=5,
        ),
        "small": ParagraphStyle(
            "small", parent=base["BodyText"], fontName="Helvetica", fontSize=8.2,
            leading=11, textColor=MUTED, spaceAfter=4,
        ),
        "q": ParagraphStyle(
            "q", parent=base["BodyText"], fontName="Helvetica-Bold", fontSize=10,
            leading=13, textColor=INK, spaceBefore=7, spaceAfter=2,
        ),
        "a": ParagraphStyle(
            "a", parent=base["BodyText"], fontName="Helvetica", fontSize=9.2,
            leading=12.4, textColor=INK, leftIndent=12, spaceAfter=4,
        ),
    }


def checklist_table(rows):
    data = [[Paragraph(f"<b>{a}</b>", styles()["body"]), Paragraph(b, styles()["body"])] for a, b in rows]
    table = Table(data, colWidths=[58 * mm, 122 * mm])
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))
    return table


def build():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT), pagesize=A4,
        leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
        title="The Reviewer's Baseline Checklist",
        author="GeoContextualize",
        subject="What to check before raising, borrowing, or verifying a conservation project",
    )
    s = styles()
    story = []

    story.append(Paragraph("The Reviewer's Baseline Checklist", s["title"]))
    story.append(Paragraph(
        "12 questions and evidence checks to run before you raise, borrow, or verify a conservation project.",
        s["subtitle"],
    ))
    story.append(Paragraph(
        "For project developers, MRV/ESG teams, lenders, and verifiers. Use it in about 20 minutes: "
        "walk your site and evidence, mark what is ready and what is a gap, then attach the gaps to your pack.",
        s["body"],
    ))

    story.append(Paragraph("What is inside", s["h1"]))
    story.append(checklist_table([
        ("12 questions", "The questions a reviewer, lender, or verifier is likely to ask — and what a good answer looks like."),
        ("Evidence checklist", "Boundary, datasets, change method, confidence, field data, manifest, delivery, and reviewer path."),
        ("Site brief", "A one-page fill-in for the site, window, datasets, field data, owner, reviewer, and evidence location."),
        ("Red flags", "The patterns that make a baseline look defensible but are not."),
        ("How to use it", "A 20-minute workflow, plus what to ask your funder or verifier."),
    ]))

    story.append(Spacer(1, 8))
    story.append(Paragraph("How to use it", s["h1"]))
    story.append(Paragraph(
        "Do not start with the report. Start with the boundary and the question. Mark each question "
        "Ready, Gap, or Not applicable. A Gap is not a failure; it is work to do before the pack "
        "goes in front of someone with leverage. If you cannot answer a question, say so and explain "
        "what you would need to answer it — that is more credible than an unexplained number.",
        s["body"],
    ))

    story.append(PageBreak())
    story.append(Paragraph("The 12 questions", s["h1"]))
    questions = [
        ("1. Is the boundary the same one everywhere?",
         "Application, agreement, monitoring plan, map, and field data should describe the same place. Check the boundary file, CRS, area, and any simplification or generalisation."),
        ("2. Which years and scenes define baseline and change?",
         "Name the baseline and comparison windows, scenes, and seasons. Check cloud, haze, resampling, and whether the two dates are comparable."),
        ("3. What is the dominant land cover now and historically?",
         "Report the classes and shares at the stated resolution. A single dominant class is not the same as a full composition."),
        ("4. Where and how much changed?",
         "Separate real change from cloud, rain, season, classification, and resolution. Show the transition matrix and the stable share."),
        ("5. Is the change real, or an artifact?",
         "Test the obvious alternatives: cloud/shadow, seasonal greening, drought, fire, harvest, classification error, and boundary mismatch."),
        ("6. What terrain and climate context matters?",
         "Elevation, slope, aspect, ruggedness, rainfall seasonality, and drought can explain or contradict a land-cover story. State the window and normal."),
        ("7. What field data exists, and how was it enriched?",
         "List source, collector, date, method, and whether points were sampled to elevation, land cover, NDVI, and rainfall. Flag gaps and outliers."),
        ("8. Is every number source-traced?",
         "Source, resolution, date/window, method, processing version, and confidence should be traceable figure by figure."),
        ("9. What are the confidence grades and why?",
         "Confidence is a claim about the evidence, not a vibe. State the rule, the data gaps, and what would raise or lower confidence."),
        ("10. What are the limitations?",
         "Say what the reading is not: not a legal determination, not field verification, not certification, not a credit issuance."),
        ("11. What will a reviewer, lender, or verifier challenge?",
         "Pre-write the likely challenges and the evidence response. The weakest question is the one you have not asked yourself."),
        ("12. Can they follow the pack figure by figure?",
         "Check the PDF, JSON, CSV, and manifest. Can a reviewer go from headline to source, date, method, and caveat without asking you?"),
    ]
    for q, a in questions:
        story.append(Paragraph(q, s["q"]))
        story.append(Paragraph(a, s["a"]))

    story.append(PageBreak())
    story.append(Paragraph("Evidence checklist", s["h1"]))
    story.append(Paragraph("Mark each item Ready, Gap, or Not applicable. A Gap is work, not a verdict.", s["small"]))
    story.append(Spacer(1, 4))
    story.append(checklist_table([
        ("Boundary", "Same boundary, CRS, area, and simplification across application, agreement, map, and monitoring plan."),
        ("Datasets", "Named sources, resolutions, years/seasons, and whether each is current or historical."),
        ("Change method", "Baseline/comparison windows, cell size, classification method, transition matrix, and stable share."),
        ("Artifacts", "Cloud, haze, seasonality, fire, harvest, resampling, and boundary mismatch checked."),
        ("Confidence", "Rule-based grade, reasons, data gaps, and what would change the grade."),
        ("Field data", "Source, collector, date, method, enrichment (elevation, land cover, NDVI, rainfall), flags, and export."),
        ("Manifest", "Every figure traceable to source, date, method, processing version, and caveat."),
        ("Delivery", "PDF, JSON, CSV, manifest, and reviewer path; permissions, expiry, and print/present use."),
        ("Limitations", "What the reading is not, what is unknown, and what would change the conclusion."),
    ]))

    story.append(Paragraph("Red flags", s["h1"]))
    for flag in [
        "A single source or undated map is treated as the whole baseline.",
        "A headline number has no boundary, window, resolution, or method behind it.",
        "Change is claimed without checking cloud, season, fire, harvest, or classification.",
        "Field data is attached to a site but never enriched or exported.",
        "Confidence is stated without a rule, reason, or data-gap note.",
        "The pack cannot be followed from headline to source and caveat.",
    ]:
        story.append(Paragraph(f"• {flag}", s["body"]))

    story.append(Paragraph("Site brief", s["h1"]))
    story.append(Paragraph("Fill this in before the pack goes to a reviewer.", s["small"]))
    brief_rows = [
        ("Site / project", ""),
        ("Boundary file / CRS / area", ""),
        ("Baseline window / comparison window", ""),
        ("Datasets and scenes used", ""),
        ("Field data source / dates / method", ""),
        ("Evidence location / manifest", ""),
        ("Owner / reviewer / next action / date", ""),
    ]
    data = [[Paragraph(f"<b>{a}</b>", s["body"]), Paragraph(b or "&nbsp;", s["body"])] for a, b in brief_rows]
    table = Table(data, colWidths=[62 * mm, 118 * mm])
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(table)

    story.append(Spacer(1, 10))
    story.append(Paragraph("What to ask your funder or verifier", s["h1"]))
    for q in [
        "What boundary, window, and resolution do you need to see?",
        "Which evidence would you accept as baseline, and what would you challenge?",
        "What field data, if any, is required — and how should it be enriched?",
        "What format and reviewer path do you need (PDF, JSON, CSV, manifest)?",
        "What would make you accept the pack, and what would make you send it back?",
    ]:
        story.append(Paragraph(f"• {q}", s["body"]))

    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "This checklist is a working aid, not a compliance verdict, certification, legal advice, or "
        "field verification. It is designed to help you prepare evidence for your own process and experts.",
        s["small"],
    ))

    doc.build(story)
    print(OUT)


if __name__ == "__main__":
    build()