"""Build the real sample library from live dashboard readings.

Source of truth: the three saved project readings in client/public/samples/
(<id>-reading.json), which were produced by the production API from real
boundaries:

- greater-mara  GME_Maasai_mara.geojson (Greater Mara Ecosystem)
- eastern-cape  geoBoundaries ZAF ADM2 — O.R. Tambo
- xingu         geoBoundaries BRA ADM2 — Brasil Novo (Xingu basin)

The script emits the per-sample CSV/manifest and regenerates client/lib/samples.ts
so the slideshow, cards, PDFs, JSON, CSV and manifest all show the same numbers.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "client" / "public" / "samples"
import evidence  # noqa: E402
import rainfall  # noqa: E402

DATE = datetime.date.today().isoformat()
META = [
    {
        "id": "greater-mara", "key": "mara", "tab": "Greater Mara · Kenya",
        "kicker": "East Africa · Greater Mara Ecosystem",
        "title": "Greater Mara baseline pack", "displayTitle": "Greater Mara baseline pack",
        "location": "Greater Mara, Kenya", "boundary_source": "GME_Maasai_mara.geojson",
        "reviewer": "https://geocontextualize.tech/d/909f82fff31a7805",
        "cache_key": "2e430ec17f8319728a348482be3169eb",
    },
    {
        "id": "eastern-cape", "key": "or-tambo", "tab": "Eastern Cape · South Africa",
        "kicker": "Southern Africa · Eastern Cape rangelands",
        "title": "O.R. Tambo baseline pack", "displayTitle": "O.R. Tambo baseline pack",
        "location": "O.R. Tambo, Eastern Cape, South Africa",
        "boundary_source": "geoBoundaries ZAF ADM2 · O.R. Tambo",
        "reviewer": "https://geocontextualize.tech/d/8466692d60474135",
        "cache_key": "7c5ff1d1883a53ccd4d574e8c3d4880b",
    },
    {
        "id": "xingu", "key": "brasil-novo", "tab": "Pará · Brazil",
        "kicker": "South America · Xingu basin frontier",
        "title": "Brasil Novo baseline pack", "displayTitle": "Brasil Novo baseline pack",
        "location": "Brasil Novo, Pará, Brazil",
        "boundary_source": "geoBoundaries BRA ADM2 · Brasil Novo",
        "reviewer": "https://geocontextualize.tech/d/818dc1c44a180b89",
        "cache_key": "16c3993eb62243f0ce1792c863cf9c80",
    },
]


def n(value, digits=1):
    if not isinstance(value, (int, float)):
        return "—"
    from decimal import Decimal, ROUND_HALF_UP
    quantum = Decimal("1") if digits == 0 else Decimal("1." + "0" * digits)
    rounded = Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP)
    return f"{rounded:,.{digits}f}"


def landcover_entries(lc):
    return sorted(((k, v) for k, v in (lc.get("classes") or {}).items() if isinstance(v, (int, float)) and v > 0.05),
                  key=lambda item: item[1], reverse=True)


def rain_info(summary):
    r = summary.get("rainfall") or {}
    series = r.get("series") or []
    total = sum(x.get("precip_mm") or 0 for x in series)
    normal = sum(x.get("normal_mm") or 0 for x in series)
    anomaly = ((total - normal) / normal * 100) if normal else None
    return r, series, total, normal, anomaly


def veg_info(summary):
    v = summary.get("vegetation_series") or {}
    series = v.get("series") or []
    in_window = [x for x in series if str(x.get("month") or "")[:7].startswith("2025-")]
    return v, in_window


def grade_of(conf, label):
    for row in (conf or {}).get("rows", []):
        if row.get("label") == label:
            return row.get("grade", "—"), (row.get("reasons") or [""])[0]
    return "—", ""


def resolution_text(payload, fallback_m=250):
    m = payload.get("resolution_m")
    if isinstance(m, (int, float)) and m:
        return f"{m:g} m"
    km = payload.get("resolution_km")
    if isinstance(km, (int, float)) and km:
        return f"{km:g} km"
    return f"{fallback_m:g} m"


def findings(summary, meta):
    dem = summary.get("dem") or {}
    lc = summary.get("landcover") or {}
    hist = summary.get("landcover_history") or {}
    ch = hist.get("change") or {}
    ndvi = summary.get("ndvi") or {}
    rain, rseries, rtotal, rnormal, ranom = rain_info(summary)
    conf = summary.get("confidence") or {}
    caveats = [c for c in (summary.get("caveats") or []) if c]
    entries = landcover_entries(lc)
    ll = ", ".join(f"{n(v, 1)}% {k.lower()}" for k, v in entries[:3] if k != "Water")
    slope = (dem.get("terrain") or {}).get("slope_mean_deg")
    terrain = dem.get("terrain_type")
    here = f"{ll} ({lc.get('year')} classification). Mean elevation is {n(dem.get('mean'), 0)} m"
    if terrain:
        here += f" ({str(terrain).lower()})"
    if slope is not None:
        here += f", mean slope {n(slope, 1)}°"
    here += "."
    if rseries:
        here += f" Rainfall over the {len(rseries)} available months of 2025 totalled {n(rtotal, 0)} mm"
        if ranom is not None:
            here += f", {ranom:+.1f}% vs the stated normal"
        here += "."
    trans = (ch.get("transitions") or [])[:2]
    trans_txt = ""
    if trans:
        trans_txt = (f" The largest transition is {str(trans[0].get('from_label')).lower()} to "
                     f"{str(trans[0].get('to_label')).lower()} ({n(trans[0].get('changed_pct'), 0)}% of changed cells)")
        if len(trans) > 1:
            trans_txt += (f"; next is {str(trans[1].get('from_label')).lower()} to "
                          f"{str(trans[1].get('to_label')).lower()} ({n(trans[1].get('changed_pct'), 0)}%).")
        else:
            trans_txt += "."
    changed = (f"{n(ch.get('changed_pct'), 1)}% of analysis cells changed land-cover class between "
               f"{ch.get('from_year')} and {ch.get('to_year')} — about {n(ch.get('changed_area_km2'), 0)} km².{trans_txt} "
               "Change is a cell-by-cell comparison of annual maps, not a causal attribution.")
    rows = conf.get("rows") or []
    confident = ". ".join(
        f"{row.get('label')}: {row.get('grade')}" + (f" — {str((row.get('reasons') or [''])[0]).rstrip('.')}" if (row.get('reasons') or [''])[0] else "")
        for row in rows
    ) + "."
    missing = []
    missing.append("field observations (none attached; land-cover agreement with the ground is untested)")
    missing.extend(str(c).rstrip(".") for c in caveats)
    missing.append("soil, species/biodiversity value, carbon stock and additionality are not measured by this pack")
    return [
        {"n": "01", "title": "What is here", "body": here},
        {"n": "02", "title": "What changed", "body": changed},
        {"n": "03", "title": "How confident we are", "body": confident},
        {"n": "04", "title": "What is missing", "body": "; ".join(missing) + "."},
    ]


def evidence_rows(summary, meta):
    dem = summary.get("dem") or {}
    lc = summary.get("landcover") or {}
    hist = summary.get("landcover_history") or {}
    ndvi = summary.get("ndvi") or {}
    rain, rseries, rtotal, rnormal, ranom = rain_info(summary)
    conf = summary.get("confidence") or {}
    caveats = " ".join(summary.get("caveats") or [])
    veg, vseries = veg_info(summary)
    rows = []
    bg, br = grade_of(conf, "Boundary")
    rows.append({"dataset": "Boundary", "answers": "What area is being judged?", "source": meta["boundary_source"],
                 "when": "Pinned for this reading", "confidence": bg.capitalize(),
                 "limit": "Depends on the outline supplied. No cadastral or legal verification."})
    def add(dataset, answers, payload, conf_label, default_limit, fallback_when):
        g, reason = grade_of(conf, conf_label)
        source = payload.get("source") or (payload.get("sensor") or {}).get("label") or default_limit
        if dataset == "Elevation & terrain":
            source = (payload.get("evidence") or {}).get("source") or "Copernicus DEM GLO-30 · 30 m"
        when = fallback_when
        window = payload.get("window")
        if isinstance(window, dict) and window.get("start"):
            when = f"{str(window.get('start'))[:10]} → {str(window.get('end') or '')[:10]}"
        elif payload.get("year"):
            when = str(payload.get("year"))
        limit = payload.get("warning") or payload.get("caveat") or payload.get("note") or ""
        if not limit:
            limit = ""
        if dataset == "Elevation & terrain" and "Elevation:" in caveats:
            elev_caveat = next((c for c in (summary.get("caveats") or []) if c.startswith("Elevation:")), "")
            limit = elev_caveat.replace("Elevation: ", "")
        if dataset == "Rainfall" and not limit:
            limit = f"Gridded product; check its resolution against the boundary. Series ends {str((rseries[-1] if rseries else {}).get('month') or '—')[:10]}."
        if not limit:
            limit = "See the reading limits and confidence reasons."
        rows.append({
            "dataset": dataset, "answers": answers, "source": source,
            "when": when, "confidence": g.capitalize(), "limit": limit,
        })
    add("Elevation & terrain", "What is the physical setting?", dem, "Elevation", "Copernicus DEM GLO-30 · 30 m", "2021 release")
    add("Land cover", "What is here now?", lc, "Land cover", "Esri 10 m Land Cover", str(lc.get("year") or "—"))
    add("Land-cover history", "What changed?", hist, "Land-cover history", "Esri 10 m annual series", "2017–2023")
    add("Vegetation", "How is the cover performing?", ndvi, "Vegetation", "MODIS MOD13Q1", "2025 window")
    add("Rainfall", "Was the window normal?", rain, "Rainfall", "CHIRPS / ERA5", "2025 window")
    rows.append({"dataset": "Field observations", "answers": "Does the ground agree?", "source": "None attached in this sample",
                 "when": "—", "confidence": "Unconfirmed", "limit": "Upload CSV/GeoJSON/Kobo/ODK or connect ArcGIS/EarthRanger to close this gap."})
    return rows


def build_series_csv(reading, meta):
    summary = reading["summary"]
    rain, rseries, _, _, _ = rain_info(summary)
    veg, _ = veg_info(summary)
    veg_series = veg.get("series") or []
    months = sorted({str(row.get("month") or "")[:7] for row in rseries} | {str(row.get("month") or "")[:7] for row in veg_series})
    rmap = {str(row.get("month") or "")[:7]: row for row in rseries}
    vmap = {str(row.get("month") or "")[:7]: row for row in veg_series}
    cols = ["area_id", "area_km2", "month", "rainfall_mm", "rainfall_normal_mm", "rainfall_anomaly_mm", "rainfall_anomaly_pct",
            "rainfall_product", "rainfall_source", "rainfall_version", "rainfall_resolution_km", "rainfall_licence",
            "rainfall_license_url", "rainfall_attribution", "rainfall_doi", "rainfall_reference_period",
            "rainfall_data_status", "rainfall_preliminary", "ndvi", "ndvi_normal", "ndvi_anomaly",
            "ndvi_anomaly_pct", "ndvi_source", "ndvi_resolution_km", "ndvi_doi", "window_start", "window_end", "generated_at"]
    path = OUT / f"{meta['id']}-series.csv"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols)
        for month in months:
            r = rmap.get(month) or {}; v = vmap.get(month) or {}
            reference = rain.get("reference_period") or {}
            ref_text = reference.get("standard") or f"{reference.get('start', '')}–{reference.get('end', '')}".strip("–")
            w.writerow([
                meta["cache_key"], summary.get("analysis", {}).get("area_km2", ""), month,
                r.get("precip_mm", ""), r.get("normal_mm", ""), r.get("anomaly_mm", ""), r.get("anomaly_pct", ""),
                rain.get("product"), rain.get("source"), rain.get("version"), rain.get("resolution_km"),
                rain.get("licence") or rain.get("license"), rain.get("license_url"), rain.get("attribution"),
                rain.get("doi"), ref_text, r.get("data_status", ""), month in (rain.get("preliminary_months") or []),
                v.get("value", ""), v.get("normal", ""), v.get("anomaly", ""), v.get("anomaly_pct", ""),
                ndvi_source(summary), 0.25, "", reading["site"]["window"]["start"], reading["site"]["window"]["end"], DATE,
            ])
    return len(months)


def ndvi_source(summary):
    return ((summary.get("ndvi") or {}).get("sensor") or {}).get("label") or "MODIS MOD13Q1"


def refresh_rainfall(reading, meta):
    """Recompute the rainfall series with CHIRPS v3.0 and refresh provenance."""
    summary = reading["summary"]
    geom = reading["site"]["boundary"]
    window = reading["site"].get("window") or {}
    start = window.get("start") or "2025-01-01"
    end = window.get("end") or "2025-12-31"
    payload = rainfall.build_and_cache(
        geom, start=start, end=end, product="chirps", upload=False,
        label=meta["location"],
    )
    import main

    payload = main._with_rainfall_evidence(payload, "chirps")
    payload["window"] = {"start": start, "end": end}
    summary["rainfall"] = payload
    caveats = [c for c in (summary.get("caveats") or []) if not str(c).startswith("Rainfall")]
    fresh = main._caveats({"feature": {}}, {}, {}, {}, payload)
    for line in fresh:
        if line not in caveats:
            caveats.append(line)
    summary["caveats"] = caveats
    polygon_area = evidence.geodesic_area_km2(geom)
    if polygon_area is not None:
        summary.setdefault("analysis", {})["area_km2"] = round(polygon_area, 2)
        reading["site"]["area_km2"] = round(polygon_area, 2)
    reading["generated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    reading["summary"] = evidence.normalise_summary(summary, geom)
    return reading


def build_pack_outputs(reading, meta):
    import report

    summary = reading["summary"]
    geom = reading["site"]["boundary"]
    window = reading["site"].get("window") or {}
    rain = summary.get("rainfall") or {}
    app_version = ((summary.get("analysis") or {}).get("app_version") or "unknown")
    manifest = evidence._evidence_manifest(
        geom, summary,
        datasets=sorted(k for k in ("dem", "landcover", "landcover_history", "ndvi", "rainfall", "vegetation_series") if summary.get(k)),
        window={"start": (window.get("start") or "")[:10], "end": (window.get("end") or "")[:10]},
        app_version=app_version,
        extra={"status": "final", "name": meta["displayTitle"]},
    )
    (OUT / f"{meta['id']}-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    pdf = report.build_pack_pdf(
        summary, geometry=geom, records=[], label=meta["displayTitle"],
        file_name=None, window_start=window.get("start"), window_end=window.get("end"),
        cache_key=meta["cache_key"], product=(rain.get("product") or "chirps"),
        app_version=app_version, draft=False,
    )
    (OUT / f"{meta['id']}-pack.pdf").write_bytes(pdf)
    return manifest


def main():
    refresh = "--refresh-rainfall" in sys.argv
    slides = []
    for meta in META:
        reading_path = OUT / f"{meta['id']}-reading.json"
        if not reading_path.exists():
            print("missing", reading_path); continue
        reading = json.loads(reading_path.read_text())
        if refresh:
            print("refreshing CHIRPS v3.0 for", meta["id"], flush=True)
            reading = refresh_rainfall(reading, meta)
            reading_path.write_text(json.dumps(reading, indent=2) + "\n")
        else:
            boundary = reading["site"].get("boundary")
            polygon_area = evidence.geodesic_area_km2(boundary)
            if polygon_area is not None:
                reading["site"]["area_km2"] = round(polygon_area, 2)
                reading["summary"].setdefault("analysis", {})["area_km2"] = round(polygon_area, 2)
            reading["summary"] = evidence.normalise_summary(reading["summary"], boundary)
            reading_path.write_text(json.dumps(reading, indent=2) + "\n")
        build_pack_outputs(reading, meta)
        summary = reading["summary"]
        conf = summary.get("confidence") or {}
        area = summary.get("analysis", {}).get("area_km2")
        dem = summary.get("dem") or {}; lc = summary.get("landcover") or {}; hist = summary.get("landcover_history") or {}
        ch = hist.get("change") or {}; ndvi = summary.get("ndvi") or {}
        rain, rseries, rtotal, rnormal, ranom = rain_info(summary)
        entries = landcover_entries(lc)
        top = entries[0] if entries else ("—", 0)
        other = ", ".join(f"{n(v, 1)}% {k.lower()}" for k, v in entries[1:3])
        res_note = "resolved at 250 m" if (lc.get("resolution_m") or 0) > 30 else "Esri 10 m"
        figures = [
            {"label": "Area", "value": f"{n(area, 0)} km²", "note": "Boundary · polygon geodesic area"},
            {"label": "Elevation", "value": f"{n(dem.get('mean'), 0)} m", "note": f"Mean · {n(dem.get('min'), 0)}–{n(dem.get('max'), 0)} m · Copernicus DEM"},
            {"label": "Land cover", "value": f"{n(top[1], 1)}% {top[0].lower()}", "note": f"{other or '—'} · {lc.get('year')} · {res_note}"},
            {"label": "Land-cover change", "value": f"{n(ch.get('changed_pct'), 1)}%", "note": f"Changed {ch.get('from_year')}–{ch.get('to_year')} · ≈{n(ch.get('changed_area_km2'), 0)} km²"},
            {"label": "Vegetation", "value": f"NDVI {n(ndvi.get('mean'), 2)}", "note": f"Mean of {ndvi.get('scene_count', '—')} scenes · {ndvi_source(summary)} · {ndvi.get('resolution_m', 250)} m"},
            {"label": "Rainfall", "value": f"{n(rtotal, 0)} mm", "note": f"{len(rseries)} months · {ranom:+.1f}% vs normal · {(rain.get('product') or '').upper()} v{rain.get('version') or '—'} · {rain.get('resolution_km') or '—'} km"},
        ]
        manifest = json.loads((OUT / f"{meta['id']}-manifest.json").read_text())
        excerpt = {k: manifest[k] for k in ("schema", "status", "application_version", "window", "datasets", "area", "sources", "boundary_sha256", "summary_sha256", "field_observations", "confidence") if k in manifest}
        caveats = summary.get("caveats") or []
        whats = ["No field observations attached; ground agreement is untested."]
        whats += [c for c in caveats if c.startswith(("Elevation:", "Rainfall", "Terrain:"))][:3]
        prelim = rain.get("preliminary_months") or []
        if prelim:
            whats.append(f"{len(prelim)} preliminary CHIRPS v3.0 month(s) are included and may be revised.")
        whats.append("CHIRPS v3.0 data: UCSB Climate Hazards Center, processed by dynamical.org, CC-BY-4.0.")
        whats += ["Soil, species/biodiversity value, carbon stocks and additionality are out of scope."]
        top_line = findings(summary, meta)[0]["body"].split(". ")[0] + "."
        if len(top_line) > 180:
            top_line = findings(summary, meta)[0]["body"][:177].rsplit(" ", 1)[0] + "…"
        slides.append({
            "id": meta["id"], "tab": meta["tab"], "kicker": meta["kicker"],
            "title": meta["title"], "displayTitle": meta["displayTitle"],
            "tagline": f"A real {n(area, 0)} km² {meta['location']} reading taken from the live dashboard: {n(top[1], 1)}% {top[0].lower()}, {n(ch.get('changed_pct'), 1)}% land-cover change ({ch.get('from_year')}–{ch.get('to_year')}), {n(rtotal, 0)} mm rainfall in 2025 — and the limits that come with it.",
            "location": meta["location"], "window": "2025-01-01 → 2025-12-31", "windowShort": "2025 · full year",
            "area": f"{n(area, 0)} km²", "topLine": top_line,
            "figures": figures, "findings": findings(summary, meta), "evidence": evidence_rows(summary, meta),
            "manifest": excerpt,
            "whatsMissing": whats,
            "reviewerUrl": meta["reviewer"],
            "downloads": {
                "pdf": f"/samples/{meta['id']}-pack.pdf", "csv": f"/samples/{meta['id']}-series.csv",
                "json": f"/samples/{meta['id']}-reading.json", "manifest": f"/samples/{meta['id']}-manifest.json",
            },
        })
        months = build_series_csv(reading, meta)
        print("built", meta["id"], "months", months, "confidence:", conf.get("label"))
    header = '''export interface SampleFigure {
  label: string;
  value: string;
  note: string;
}

export interface SampleFinding {
  n: string;
  title: string;
  body: string;
}

export interface SampleEvidenceRow {
  dataset: string;
  answers: string;
  source: string;
  when: string;
  confidence: string;
  limit: string;
}

export interface SampleSlide {
  id: 'greater-mara' | 'eastern-cape' | 'xingu';
  tab: string;
  kicker: string;
  title: string;
  displayTitle: string;
  tagline: string;
  location: string;
  window: string;
  windowShort: string;
  area: string;
  topLine: string;
  figures: SampleFigure[];
  findings: SampleFinding[];
  evidence: SampleEvidenceRow[];
  manifest: Record<string, unknown>;
  whatsMissing: string[];
  reviewerUrl: string;
  downloads: {
    pdf: string;
    csv: string;
    json: string;
    manifest: string;
  };
}

'''
    (ROOT / "client" / "lib" / "samples.ts").write_text(header + "export const SAMPLES: SampleSlide[] = " + json.dumps(slides, indent=2) + ";\n")
    print("wrote client/lib/samples.ts")


if __name__ == "__main__":
    main()
