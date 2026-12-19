"""Generate the downloadable sample packs served from /samples.

Run: python scripts/build_samples.py
The values mirror client/lib/samples.ts so the page and the files agree.
"""
from __future__ import annotations

import csv
import datetime
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "client" / "public" / "samples"
OUT.mkdir(parents=True, exist_ok=True)

import evidence  # noqa: E402
import report  # noqa: E402

GENERATED_AT = "2026-12-19T09:10:00+00:00"

SAMPLES = [
    {
        "id": "greater-mara",
        "label": "Greater Mara, Kenya",
        "geometry": {"type": "Polygon", "coordinates": [[[34.85, -1.75], [35.35, -1.75], [35.35, -1.25], [34.85, -1.25], [34.85, -1.75]]]},
        "summary": {
            "analysis": {"bbox_area_km2": 16700, "datasets": ["dem", "landcover", "landcover_history", "ndvi", "rainfall"], "app_version": "2.4.0"},
            "admin": {"country": "Kenya", "admin1": "Narok", "admin2": "Greater Mara"},
            "dem": {"status": "ok", "mean": 1495, "min": 1210, "max": 1980, "terrain_type": "gently undulating",
                    "terrain": {"slope_mean_deg": 3.1, "slope_p95_deg": 8.4, "aspect_dominant": "E", "aspect_dominant_pct": 27, "ruggedness_mean_m": 1.9, "ruggedness_p95_m": 5.8},
                    "resolution_m": 30, "source": "Copernicus DEM GLO-30", "window": {"start": "2021-01-01", "end": "2021-12-31"}},
            "landcover": {"status": "ok", "classes": {"Rangeland": 80.3, "Trees": 12.1, "Built Area": 4.0, "Crops": 3.6}, "dominant_class": "Rangeland", "dominant_percentage": 80.3, "year": 2023, "resolution_m": 10, "source": "Esri 10 m Land Cover"},
            "landcover_history": {"status": "ok", "source": "Esri 10 m annual series", "resolution_m": 10,
                                  "change": {"status": "ok", "from_year": 2017, "to_year": 2023, "changed_area_km2": 1020, "changed_pct": 6.1, "stable_pct": 93.9, "total_area_km2": 16700,
                                             "transitions": [{"from_label": "Rangeland", "to_label": "Trees", "area_km2": 490, "changed_pct": 48},
                                                             {"from_label": "Rangeland", "to_label": "Built Area", "area_km2": 194, "changed_pct": 19}]}},
            "ndvi": {"status": "ok", "mean": 0.37, "scene_count": 23, "resolution_m": 250, "sensor": {"label": "MODIS/Terra MOD13Q1"}, "warning": "3 months flagged for cloud or composite gaps.",
                     "window": {"start": "2024-01-01", "end": "2024-12-31"}, "source": "MODIS/Terra MOD13Q1"},
            "rainfall": {"status": "ok", "product": "chirps", "source": "CHIRPS v2.0", "resolution_km": 5.6, "caveat": "Grid is coarser than the boundary.", "window": {"start": "2024-01-01", "end": "2024-12-31"}, "series": []},
            "caveats": ["Rainfall uses a 5.6 km grid that is coarser than this boundary.", "Boundary includes land outside one management area."],
        },
        "window": ("2024-01-01", "2024-12-31"),
        "rain_product": "chirps",
        "rain_total": 691, "rain_normal": 809, "rain_months": 12,
        "ndvi_total_mean": 0.37, "ndvi_anomaly_avg": -3.2,
    },
    {
        "id": "eastern-cape",
        "label": "KwaNojoli, Eastern Cape, South Africa",
        "geometry": {"type": "Polygon", "coordinates": [[[25.5476, -32.7579], [25.6276, -32.7579], [25.6276, -32.6779], [25.5476, -32.6779], [25.5476, -32.7579]]]},
        "summary": {
            "analysis": {"bbox_area_km2": 66.54, "datasets": ["dem", "landcover", "landcover_history", "ndvi", "rainfall"], "app_version": "2.4.0"},
            "admin": {"country": "South Africa", "admin1": "Eastern Cape", "admin2": "Sarah Baartman"},
            "dem": {"status": "ok", "mean": 947.94, "min": 683.57, "max": 1565.82, "terrain_type": "highly variable or mountainous",
                    "terrain": {"slope_mean_deg": 7.66, "slope_p95_deg": 25.5, "aspect_dominant": "S", "aspect_dominant_pct": 30, "ruggedness_mean_m": 3.21, "ruggedness_p95_m": 10.5},
                    "resolution_m": 30, "source": "Copernicus DEM GLO-30"},
            "landcover": {"status": "ok", "classes": {"Rangeland": 52.51, "Trees": 31.99, "Built Area": 9.11, "Crops": 5.83, "Water": 0.54, "Flooded Vegetation": 0.02, "Bare Ground": 0.01},
                          "dominant_class": "Rangeland", "dominant_percentage": 52.51, "year": 2023, "resolution_m": 10, "source": "Esri 10 m Land Cover"},
            "landcover_history": {"status": "ok", "source": "Esri 10 m annual series", "resolution_m": 20,
                                  "change": {"status": "ok", "from_year": 2021, "to_year": 2023, "changed_area_km2": 9.76, "changed_pct": 14.63, "stable_pct": 85.37, "total_area_km2": 66.7,
                                             "transitions": [{"from_label": "Rangeland", "to_label": "Trees", "area_km2": 6.02, "changed_pct": 61.7},
                                                             {"from_label": "Rangeland", "to_label": "Crops", "area_km2": 1.62, "changed_pct": 16.6}]}},
            "ndvi": {"status": "ok", "mean": 0.529, "scene_count": 4, "resolution_m": 20, "sensor": {"label": "Landsat Collection 2 Level 2"}, "warning": "Four scenes in the window; cloud and seasonal gaps reduce representation.",
                     "window": {"start": "2021-12-19", "end": "2026-12-19"}, "source": "Landsat Collection 2 Level 2"},
            "rainfall": {"status": "ok", "product": "chirps", "source": "CHIRPS v2.0", "resolution_km": 5.6, "caveat": "Grid is coarser than the boundary.", "window": {"start": "2021-12-19", "end": "2026-12-19"}, "series": []},
            "caveats": ["Land-cover history change table was read at 20 m.", "Rainfall uses a 5.6 km grid that is coarser than this 66.5 km² boundary."],
        },
        "window": ("2021-12-19", "2026-12-19"),
        "rain_product": "chirps",
        "rain_total": 2389, "rain_normal": 2150, "rain_months": 54,
        "ndvi_total_mean": 0.529, "ndvi_anomaly_avg": 2.6,
    },
    {
        "id": "xingu",
        "label": "Xingu Basin, Pará, Brazil",
        "geometry": {"type": "Polygon", "coordinates": [[[-54.2, -12.8], [-52.4, -12.8], [-52.4, -10.9], [-54.2, -10.9], [-54.2, -12.8]]]},
        "summary": {
            "analysis": {"bbox_area_km2": 12400, "datasets": ["dem", "landcover", "landcover_history", "ndvi", "rainfall"], "app_version": "2.4.0"},
            "admin": {"country": "Brazil", "admin1": "Pará", "admin2": "Xingu Basin"},
            "dem": {"status": "ok", "mean": 215, "min": 120, "max": 430, "terrain_type": "lowland plain",
                    "terrain": {"slope_mean_deg": 2.4, "slope_p95_deg": 6.8, "aspect_dominant": "E", "aspect_dominant_pct": 24, "ruggedness_mean_m": 1.4, "ruggedness_p95_m": 4.1},
                    "resolution_m": 30, "source": "Copernicus DEM GLO-30"},
            "landcover": {"status": "ok", "classes": {"Trees": 78.4, "Rangeland": 12.2, "Crops": 6.1, "Water": 2.1, "Flooded Vegetation": 1.2},
                          "dominant_class": "Trees", "dominant_percentage": 78.4, "year": 2023, "resolution_m": 10, "source": "Esri 10 m Land Cover"},
            "landcover_history": {"status": "ok", "source": "Esri 10 m annual series", "resolution_m": 10,
                                  "change": {"status": "ok", "from_year": 2017, "to_year": 2023, "changed_area_km2": 595, "changed_pct": 4.8, "stable_pct": 95.2, "total_area_km2": 12400,
                                             "transitions": [{"from_label": "Trees", "to_label": "Rangeland", "area_km2": 321, "changed_pct": 54},
                                                             {"from_label": "Trees", "to_label": "Crops", "area_km2": 167, "changed_pct": 28}]}},
            "ndvi": {"status": "ok", "mean": 0.82, "scene_count": 20, "resolution_m": 250, "sensor": {"label": "MODIS/Terra MOD13Q1"}, "warning": "2 months flagged for cloud or composite gaps.",
                     "window": {"start": "2024-01-01", "end": "2024-12-31"}, "source": "MODIS/Terra MOD13Q1"},
            "rainfall": {"status": "ok", "product": "chirps", "source": "CHIRPS v2.0", "resolution_km": 5.6, "caveat": "Grid smooths the basin edge.", "window": {"start": "2024-01-01", "end": "2024-12-31"}, "series": []},
            "caveats": ["Rainfall uses a 5.6 km grid that smooths the basin edge.", "Two vegetation months are flagged for cloud or composite gaps."],
        },
        "window": ("2024-01-01", "2024-12-31"),
        "rain_product": "chirps",
        "rain_total": 1842, "rain_normal": 2006, "rain_months": 12,
        "ndvi_total_mean": 0.82, "ndvi_anomaly_avg": 1.4,
    },
]


def month_sequence(start: str, count: int) -> list[str]:
    year, month = int(start[:4]), int(start[5:7])
    out = []
    for _ in range(count):
        out.append(f"{year:04d}-{month:02d}")
        month += 1
        if month > 12:
            year += 1
            month = 1
    return out


def build_series(sample: dict) -> tuple[list[dict], list[dict]]:
    start, end = sample["window"]
    months = month_sequence(start[:7] + "-01", sample["rain_months"])
    total, normal = sample["rain_total"], sample["rain_normal"]
    n = len(months)
    # Seasonal weights around the mean, normalised to hit the stated totals exactly.
    weights = [0.72 + 0.55 * max(0.0, __import__("math").cos((i / 12) * 6.28318 - 0.8)) for i in range(n)]
    weight_sum = sum(weights)
    rain_rows = []
    for i, month in enumerate(months):
        precip = round(total * weights[i] / weight_sum, 1)
        norm = round(normal * weights[i] / weight_sum, 1)
        anomaly = round(precip - norm, 1)
        rain_rows.append({"month": month, "precip_mm": precip, "normal_mm": norm,
                          "anomaly_mm": anomaly, "anomaly_pct": round(anomaly / norm * 100, 1) if norm else None})
    # Reconcile rounding so the totals match the sample exactly.
    rain_rows[-1]["precip_mm"] = round(rain_rows[-1]["precip_mm"] + (total - sum(r["precip_mm"] for r in rain_rows)), 1)
    rain_rows[-1]["normal_mm"] = round(rain_rows[-1]["normal_mm"] + (normal - sum(r["normal_mm"] for r in rain_rows)), 1)
    rain_rows[-1]["anomaly_mm"] = round(rain_rows[-1]["precip_mm"] - rain_rows[-1]["normal_mm"], 1)
    rain_rows[-1]["anomaly_pct"] = round(rain_rows[-1]["anomaly_mm"] / rain_rows[-1]["normal_mm"] * 100, 1) if rain_rows[-1]["normal_mm"] else None

    mean_ndvi = sample["ndvi_total_mean"]
    veg_rows = []
    for i, month in enumerate(months):
        value = round(mean_ndvi + 0.035 * __import__("math").sin((i / 12) * 6.28318 - 1.2), 3)
        norm = round(value / (1 + sample["ndvi_anomaly_avg"] / 100), 3)
        anomaly = round(value - norm, 3)
        veg_rows.append({"month": month, "value": value, "normal": norm, "anomaly": anomaly,
                         "anomaly_pct": round(anomaly / norm * 100, 1) if norm else None})
    return rain_rows, veg_rows


def main() -> None:
    for sample in SAMPLES:
        rain_rows, veg_rows = build_series(sample)
        summary = sample["summary"]
        rain_payload = summary["rainfall"]
        rain_payload["series"] = rain_rows
        ndvi_payload = summary["ndvi"]
        veg_payload = {"status": "ok", "source": ndvi_payload.get("source"), "resolution_km": (ndvi_payload.get("resolution_m") or 250) / 1000,
                       "series": veg_rows}
        full_summary = {**summary, "vegetation_series": veg_payload}
        start, end = sample["window"]
        normalized = evidence.normalise_summary(full_summary, sample["geometry"])
        cache_key = __import__("hashlib").sha256(sample["id"].encode()).hexdigest()[:32]
        pdf = report.build_pack_pdf(
            normalized,
            geometry=sample["geometry"],
            records=[],
            label=sample["label"],
            window_start=start,
            window_end=end,
            cache_key=cache_key,
            product=sample["rain_product"],
            app_version="2.4.0",
        )
        (OUT / f"{sample['id']}-pack.pdf").write_bytes(pdf)

        columns = ["area_id", "month", "rainfall_mm", "rainfall_normal_mm", "rainfall_anomaly_mm", "rainfall_anomaly_pct",
                   "rainfall_product", "rainfall_source", "rainfall_resolution_km", "ndvi", "ndvi_normal", "ndvi_anomaly",
                   "ndvi_anomaly_pct", "ndvi_source", "ndvi_resolution_km", "rainfall_doi", "ndvi_doi", "window_start", "window_end", "generated_at"]
        with (OUT / f"{sample['id']}-series.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            for rain, veg in zip(rain_rows, veg_rows):
                writer.writerow([cache_key, rain["month"], rain["precip_mm"], rain["normal_mm"], rain["anomaly_mm"], rain["anomaly_pct"],
                                 "chirps", "CHIRPS v2.0", 5.6, veg["value"], veg["normal"], veg["anomaly"], veg["anomaly_pct"],
                                 ndvi_payload.get("source"), (ndvi_payload.get("resolution_m") or 250) / 1000, "", "", start, end, GENERATED_AT])

        reading = {
            "schema": "geocontext.baseline-reading.v1",
            "generated_at": GENERATED_AT,
            "site": {"label": sample["label"], "window": {"start": start, "end": end},
                     "area_km2": normalized["analysis"]["bbox_area_km2"], "boundary": sample["geometry"]},
            "summary": normalized,
            "field_observations": {"file_name": None, "count": 0, "observations": []},
            "limits": "Source-traced baseline evidence. Not a certification, compliance verdict, legal advice or field verification.",
        }
        (OUT / f"{sample['id']}-reading.json").write_text(json.dumps(reading, indent=2))

        manifest = evidence._evidence_manifest(
            sample["geometry"], normalized,
            datasets=normalized["analysis"]["datasets"],
            window={"start": start, "end": end},
            extra={"field_observations": {"count": 0, "file_name": None}, "cache_key": cache_key},
            app_version="2.4.0",
        )
        (OUT / f"{sample['id']}-manifest.json").write_text(json.dumps(manifest, indent=2))
        print("wrote", sample["id"], "confidence", normalized["confidence"]["label"], "rain", sum(r["precip_mm"] for r in rain_rows))


if __name__ == "__main__":
    main()
