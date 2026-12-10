import unittest
from unittest import mock

import report


class ReportTests(unittest.TestCase):
    def test_a_report_is_a_pdf_with_the_reading_and_its_evidence(self):
        artefacts = {
            "dem": {"status": "ok", "mean": 1495, "terrain_type": "moderately undulating",
                    "source": "Copernicus DEM", "geometry": {"type": "Polygon", "coordinates": [[[35, -1.5], [35.03, -1.5], [35.03, -1.47], [35, -1.5]]]}},
            "landcover": {"status": "ok", "classes": {"Rangeland": 93.6, "Trees": 6.4},
                          "source": "Esri 10 m Land Cover", "resolution_m": 10},
            "landcover_history": {"status": "ok", "source": "Esri 10 m Land Cover",
                                  "change": {"status": "ok", "from_year": 2017, "to_year": 2023,
                                             "changed_pct": 5.6, "stable_pct": 94.4,
                                             "changed_area_km2": 0.6,
                                             "transitions": [{"from_label": "Rangeland", "to_label": "Trees",
                                                              "area_km2": 0.4, "changed_pct": 70}]}},
            "ndvi": {"status": "ok", "mean": 0.38, "source": "MODIS"},
            "vegetation_series": {"status": "ok", "source": "MODIS", "series": [
                {"month": "2026-08", "value": 0.38, "normal": 0.37, "anomaly_pct": 2.7},
                {"month": "2026-09", "value": 0.381, "normal": 0.37, "anomaly_pct": 3.0},
            ]},
        }
        rain = {"status": "ok", "source": "CHIRPS", "label": "Kilgoris",
                "series": [{"month": "2026-08", "precip_mm": 55, "normal_mm": 57},
                           {"month": "2026-09", "precip_mm": 60, "normal_mm": 58}]}
        with mock.patch("jobs.read_artefact", side_effect=lambda _k, i: artefacts.get(i)), \
             mock.patch("rainfall.read_cache", return_value=rain):
            pdf = report.build_pdf("a" * 32, "2025-11-01", "2026-11-01", "chirps")
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 5000)

    def test_resolution_is_always_labelled_in_one_unit(self):
        self.assertEqual(report._resolution({"resolution_m": 10}), "10 m")
        self.assertEqual(report._resolution({"resolution_km": 0.25}), "250 m")
        self.assertEqual(report._resolution({"resolution_km": 28}), "28 km")
        self.assertEqual(report._resolution({}), "—")

    def test_a_sparse_pack_still_builds(self):
        with mock.patch("jobs.read_artefact", return_value={}), \
                mock.patch("rainfall.read_cache", return_value={}):
            pdf = report.build_pdf("b" * 32, "2025-11-01", "2026-11-01", "rainfall")
        self.assertTrue(pdf.startswith(b"%PDF"))
