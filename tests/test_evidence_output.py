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
