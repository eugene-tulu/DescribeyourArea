import unittest

import evidence
import report


class EvidenceOutputContradictionTests(unittest.TestCase):
    def test_pdf_rainfall_totals_accept_a_cached_series_without_status(self):
        cached = {
            "source": "CHIRPS",
            "series": [
                {"month": "2026-08", "precip_mm": 55, "normal_mm": 57},
                {"month": "2026-09", "precip_mm": 60, "normal_mm": 58},
            ],
        }
        totals = report._rain_totals(cached)
        self.assertEqual(totals["months"], 2)
        self.assertEqual(totals["total"], 115)
        self.assertEqual(totals["normal"], 115)

    def test_pdf_rainfall_totals_still_reject_explicit_failures(self):
        self.assertEqual(report._rain_totals({"status": "not_computed"}), {})
        self.assertEqual(report._rain_totals({"status": "failed", "series": [{"precip_mm": 1}]}), {})
        self.assertEqual(report._rain_totals({"status": "ok", "series": []}), {})

    def test_manifest_area_is_never_null_even_without_summary_analysis(self):
        boundary = {
            "type": "Polygon",
            "coordinates": [[[35.0, -1.5], [35.2, -1.5], [35.2, -1.3], [35.0, -1.3], [35.0, -1.5]]],
        }
        manifest = evidence._evidence_manifest(
            boundary,
            {"admin": {"country": "Kenya", "admin1": "Narok"}},
            datasets=["dem"],
            window={"start": "2024-01-01", "end": "2024-12-31"},
            extra={"name": "Greater Mara"},
        )
        self.assertIsNotNone(manifest["area"])
        self.assertEqual(manifest["area"]["label"], "Greater Mara")
        self.assertGreater(manifest["area"]["bbox_area_km2"], 0)
        self.assertEqual(manifest["area"]["bbox_area_km2"], evidence._bbox_area_km2(boundary))

    def test_manifest_area_prefers_the_summary_figure(self):
        boundary = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}
        manifest = evidence._evidence_manifest(
            boundary,
            {"analysis": {"bbox_area_km2": 12345.6, "bbox": [0, 0, 1, 1]}},
        )
        self.assertEqual(manifest["area"]["bbox_area_km2"], 12345.6)
        self.assertEqual(manifest["area"]["bbox"], [0, 0, 1, 1])
        self.assertEqual(manifest["schema"], "geocontext.evidence-manifest.v1")


if __name__ == "__main__":
    unittest.main()


class SummaryNormalisationTests(unittest.TestCase):
    def test_completed_rainfall_removes_the_stale_missing_caveat_and_rebalances_confidence(self):
        boundary = {"type": "Polygon", "coordinates": [[[25.5, -32.7], [25.6, -32.7], [25.6, -32.6], [25.5, -32.6], [25.5, -32.7]]]}
        series = [{"month": f"2025-{m:02d}", "precip_mm": 80, "normal_mm": 70} for m in range(1, 13)]
        summary = {
            "dem": {"status": "ok", "mean": 900, "resolution_m": 30},
            "landcover": {"status": "ok", "classes": {"Rangeland": 60, "Trees": 40}, "resolution_m": 10},
            "ndvi": {"status": "ok", "mean": 0.5, "resolution_m": 20},
            "rainfall": {"status": "ok", "source": "CHIRPS", "resolution_km": 5.6, "series": series},
            "caveats": ["Rainfall: unavailable (no_precomputed_series).", "Terrain is modelled."],
            "confidence": {"rows": [], "verdict": "not_yet_defensible", "label": "Not yet defensible"},
        }
        out = evidence.normalise_summary(summary, boundary)
        self.assertEqual(out["caveats"], ["Terrain is modelled."])
        self.assertNotEqual(out["confidence"]["label"], "Not yet defensible")
        grades = {row["label"]: row["grade"] for row in out["confidence"]["rows"]}
        self.assertNotEqual(grades.get("Rainfall"), "low")

    def test_pending_rainfall_keeps_the_gap_in_the_verdict(self):
        boundary = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
        summary = {
            "dem": {"status": "ok"}, "landcover": {"status": "ok"}, "ndvi": {"status": "ok"},
            "rainfall": {"status": "not_computed"},
        }
        out = evidence.normalise_summary(summary, boundary)
        self.assertEqual(out["confidence"]["verdict"], "not_yet_defensible")


class PackPdfTests(unittest.TestCase):
    def test_pack_pdf_accepts_field_records_and_keeps_them_in_the_missing_statement(self):
        boundary = {"type": "Polygon", "coordinates": [[[25.5, -32.7], [25.6, -32.7], [25.6, -32.6], [25.5, -32.6], [25.5, -32.7]]]}
        records = [
            {"id": "plot-01", "lon": 25.55, "lat": -32.65, "timestamp": "2026-11-10", "landcover": "Rangeland",
             "ndvi": 0.42, "rainfall_mm": None, "elevation_m": 910, "flags": ["no rainfall for month"]},
            {"id": "plot-02", "lon": 25.51, "lat": -32.68, "timestamp": "2026-11-11", "landcover": "Trees",
             "ndvi": 0.55, "rainfall_mm": None, "elevation_m": 980, "flags": ["outside AOI bbox"]},
        ]
        series = [{"month": f"2025-{m:02d}", "precip_mm": 80, "normal_mm": 70} for m in range(1, 13)]
        summary = {
            "dem": {"status": "ok", "mean": 948, "resolution_m": 30},
            "landcover": {"status": "ok", "classes": {"Rangeland": 52.5, "Trees": 32.0}, "year": 2023, "resolution_m": 10},
            "landcover_history": {"status": "ok", "change": {"status": "ok", "from_year": 2021, "to_year": 2023,
                                "changed_pct": 14.6, "changed_area_km2": 9.8, "stable_pct": 85.4,
                                "transitions": [{"from_label": "Rangeland", "to_label": "Trees", "changed_pct": 62, "area_km2": 6}]}},
            "ndvi": {"status": "ok", "mean": 0.53, "resolution_m": 20},
            "rainfall": {"status": "ok", "product": "chirps", "source": "CHIRPS", "resolution_km": 5.6, "series": series},
            "analysis": {"bbox_area_km2": 66.5},
        }
        out = evidence.normalise_summary(summary, boundary)
        missing = report._finding_missing(out, report._rain_totals(out["rainfall"]), records, out.get("caveats") or [])
        self.assertIn("2 observations", missing)
        pdf = report.build_pack_pdf(
            summary, geometry=boundary, records=records, label="KwaNojoli test", file_name="plots.csv",
            window_start="2025-01-01", window_end="2025-12-31", cache_key="c" * 32, product="chirps",
        )
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 8000)


class RainfallLongitudeTests(unittest.TestCase):
    def test_era5_grid_wraps_western_hemisphere_longitudes(self):
        import rainfall

        class Dataset:
            longitude = type("Coord", (), {"values": [i * 0.25 for i in range(1440)]})()
            latitude = type("Coord", (), {"values": [-90 + i * 0.25 for i in range(721)]})()

            def __getitem__(self, key):
                return getattr(self, key)

        grid = rainfall._grid(Dataset(), [-52.5, -4.2, -51.1, -2.9])
        self.assertTrue(grid["longitudes"], "western-hemisphere bbox found no ERA5 cells")
        self.assertAlmostEqual(min(grid["longitudes"]), 307.5, places=2)
        self.assertAlmostEqual(max(grid["longitudes"]), 309.0, places=2)

    def test_era5_grid_still_finds_eastern_hemisphere_longitudes(self):
        import rainfall

        class Dataset:
            longitude = type("Coord", (), {"values": [i * 0.25 for i in range(1440)]})()
            latitude = type("Coord", (), {"values": [-90 + i * 0.25 for i in range(721)]})()

            def __getitem__(self, key):
                return getattr(self, key)

        grid = rainfall._grid(Dataset(), [28.0, -32.0, 29.5, -31.0])
        self.assertIn(28.25, grid["longitudes"])
        self.assertIn(29.25, grid["longitudes"])
