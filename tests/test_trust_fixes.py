"""Phase 1 trust fixes: one area, CHIRPS v3 provenance, DRAFT vs paid pack."""

import csv
import json
import unittest
from pathlib import Path

import evidence
import main
import rainfall
import report

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "client" / "public" / "samples"
SAMPLE_NAMES = ("greater-mara", "eastern-cape", "xingu")
CHIRPS_ATTRIBUTION = (
    "UCSB Climate Hazards Center CHIRPS version 3.0 data processed by dynamical.org "
    "from the Climate Hazards Center data archive. Funk, C., Peterson, P., Harrison, L. et al. "
    "The Climate Hazards Center Infrared Precipitation with Stations, Version 3. "
    "Sci Data 13, 718 (2026), data https://doi.org/10.15780/G2JQ0P."
)


def _load(name):
    return json.loads((SAMPLES / f"{name}-reading.json").read_text())


class AreaDefinitionTests(unittest.TestCase):
    def test_true_polygon_area_matches_workspace_and_is_used_everywhere(self):
        expected = {"greater-mara": 8076.39, "eastern-cape": 12150.98, "xingu": 6390.21}
        for name in SAMPLE_NAMES:
            with self.subTest(sample=name):
                reading = _load(name)
                boundary = reading["site"]["boundary"]
                polygon = evidence.geodesic_area_km2(boundary)
                self.assertAlmostEqual(polygon, expected[name], delta=1.0)
                self.assertAlmostEqual(reading["site"]["area_km2"], expected[name], delta=0.05)
                self.assertAlmostEqual(reading["summary"]["analysis"]["area_km2"], expected[name], delta=0.05)
                self.assertGreater(reading["summary"]["analysis"]["bbox_area_km2"], polygon * 1.5)
                manifest = json.loads((SAMPLES / f"{name}-manifest.json").read_text())
                self.assertAlmostEqual(manifest["area"]["area_km2"], expected[name], delta=0.05)
                self.assertGreater(manifest["area"]["bbox_area_km2"], polygon * 1.5)
                self.assertEqual(manifest["area"]["bbox_area_label"], "bounding-box area")
                self.assertIn("geodesic", manifest["area"]["area_definition"])

    def test_manifest_area_uses_polygon_area_and_labels_bbox_separately(self):
        reading = _load("greater-mara")
        manifest = evidence._evidence_manifest(
            reading["site"]["boundary"],
            reading["summary"],
            datasets=["rainfall"],
            window={"start": "2025-01-01", "end": "2025-12-31"},
            app_version="test",
        )
        self.assertEqual(manifest["area"]["area_km2"], round(reading["site"]["area_km2"], 2))
        self.assertEqual(manifest["area"]["bbox_area_label"], "bounding-box area")
        self.assertEqual(manifest["status"], "draft")
        final = evidence._evidence_manifest(
            reading["site"]["boundary"], reading["summary"],
            datasets=["rainfall"], window={"start": "2025-01-01", "end": "2025-12-31"},
            app_version="test", extra={"status": "final"},
        )
        self.assertEqual(final["status"], "final")

    def test_report_boundary_row_uses_polygon_area_and_names_bbox_only_as_bbox(self):
        reading = _load("greater-mara")
        summary = reading["summary"]
        rows = report._evidence_rows(
            summary, reading["site"]["boundary"], summary["confidence"], [], "chirps",
        )
        boundary = next(row for row in rows if row[0] == "Boundary")
        self.assertIn("8,076", boundary[2])
        self.assertNotIn("16,704", boundary[2])
        self.assertIn("bounding box 16,704", boundary[3])


class SampleProvenanceTests(unittest.TestCase):
    def test_samples_use_chirps_v3_with_full_provenance_and_no_preliminary_months(self):
        for name in SAMPLE_NAMES:
            with self.subTest(sample=name):
                reading = _load(name)
                rain = reading["summary"]["rainfall"]
                self.assertEqual(rain["product"], "chirps")
                self.assertEqual(rain["version"], "3.0")
                self.assertEqual(rain["licence"], "CC-BY-4.0")
                self.assertEqual(rain["license_url"], "https://creativecommons.org/licenses/by/4.0/")
                self.assertEqual(rain["doi"], "10.15780/G2JQ0P")
                self.assertEqual(rain["attribution"], CHIRPS_ATTRIBUTION)
                self.assertEqual(rain["reference_period"]["start"], "1991-01-01")
                self.assertEqual(rain["reference_period"]["end"], "2020-12-31")
                self.assertAlmostEqual(rain["resolution_km"], 5.6, delta=0.1)
                self.assertEqual(rain["preliminary_months"], [])
                self.assertEqual(len(rain["series"]), 12)
                self.assertTrue(all(row.get("data_status") == "final" for row in rain["series"]))
                manifest = json.loads((SAMPLES / f"{name}-manifest.json").read_text())
                source = manifest["sources"]["rainfall"]
                self.assertEqual(source["product"], "chirps")
                self.assertEqual(source["version"], "3.0")
                self.assertEqual(source["licence"], "CC-BY-4.0")
                self.assertEqual(source["doi"], "10.15780/G2JQ0P")
                self.assertEqual(source["attribution"], CHIRPS_ATTRIBUTION)
                self.assertEqual(source["preliminary_months"], [])
                self.assertEqual(manifest["status"], "final")

    def test_sample_csv_carries_area_and_rainfall_licence_columns(self):
        for name in SAMPLE_NAMES:
            with self.subTest(sample=name):
                with (SAMPLES / f"{name}-series.csv").open(newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertTrue(rows)
                self.assertIn("area_km2", rows[0])
                self.assertIn("rainfall_licence", rows[0])
                self.assertIn("rainfall_attribution", rows[0])
                self.assertIn("rainfall_doi", rows[0])
                self.assertIn("rainfall_reference_period", rows[0])
                self.assertIn("rainfall_data_status", rows[0])
                self.assertEqual(rows[0]["rainfall_product"], "chirps")
                self.assertEqual(rows[0]["rainfall_licence"], "CC-BY-4.0")
                self.assertEqual(rows[0]["rainfall_doi"], "10.15780/G2JQ0P")
                self.assertIn("1991-2020", rows[0]["rainfall_reference_period"])
                reading = _load(name)
                self.assertAlmostEqual(float(rows[0]["area_km2"]),
                                       reading["summary"]["analysis"]["area_km2"], delta=0.05)

    def test_samples_ts_and_landing_stats_match_the_real_outputs(self):
        samples_ts = (ROOT / "client" / "lib" / "samples.ts").read_text()
        raw = samples_ts[samples_ts.index("export const SAMPLES"):]
        eq = raw.index("=")
        samples = json.loads(raw[raw.index("[", eq): raw.rindex("]") + 1])
        landing = (ROOT / "client" / "app" / "page.tsx").read_text()
        by_id = {sample["id"]: sample for sample in samples}
        self.assertEqual(by_id["greater-mara"]["area"], "8,076 km²")
        self.assertEqual(by_id["eastern-cape"]["area"], "12,151 km²")
        self.assertEqual(by_id["xingu"]["area"], "6,390 km²")
        self.assertIn("CHIRPS v3.0", samples_ts)
        for needle in ("8,076 km²", "12,151 km²", "6,390 km²", "1,003 mm", "905 mm", "2,208 mm"):
            self.assertIn(needle, landing, f"{needle} missing from landing page")
        for needle in ("1,003 mm", "905 mm", "2,208 mm"):
            self.assertIn(needle, samples_ts)
        self.assertNotIn("16,704 km²", landing)
        self.assertNotIn("1,065 mm", landing)
        self.assertNotIn("1,149 mm", landing)
        self.assertNotIn("1,465 mm", landing)

    def test_confidence_includes_landcover_history_and_downgrades_preliminary_or_fallback(self):
        reading = _load("greater-mara")
        summary = evidence.normalise_summary(reading["summary"], reading["site"]["boundary"])
        labels = [row["label"] for row in summary["confidence"]["rows"]]
        self.assertIn("Land-cover history", labels)
        history = next(row for row in summary["confidence"]["rows"] if row["label"] == "Land-cover history")
        self.assertIn(history["grade"], ("high", "medium", "low"))
        self.assertTrue(history["reasons"])

        rain = dict(reading["summary"]["rainfall"])
        rain["preliminary_months"] = ["2025-12-01"]
        confidence = evidence._confidence(
            reading["site"]["boundary"], ("rainfall",), None, None, None, rain,
        )
        row = next(item for item in confidence["rows"] if item["label"] == "Rainfall")
        self.assertEqual(row["grade"], "medium")
        self.assertIn("preliminary", " ".join(row["reasons"]).lower())

        rain["preliminary_months"] = []
        rain["fallback"] = {"reason": "outside_domain", "message": "Boundary extends outside CHIRPS v3's 60°N–60°S domain; ERA5 was used instead."}
        confidence = evidence._confidence(
            reading["site"]["boundary"], ("rainfall",), None, None, None, rain,
        )
        row = next(item for item in confidence["rows"] if item["label"] == "Rainfall")
        self.assertEqual(row["grade"], "medium")
        self.assertIn("ERA5", " ".join(row["reasons"]))


class DraftAndDefaultsTests(unittest.TestCase):
    def test_pdf_draft_banner_and_metadata_are_distinct_from_the_paid_pack(self):
        reading = _load("greater-mara")
        kwargs = dict(
            geometry=reading["site"]["boundary"], records=[], label="Greater Mara",
            window_start="2025-01-01", window_end="2025-12-31",
        )
        draft = report.build_pack_pdf(reading["summary"], draft=True, **kwargs)
        final = report.build_pack_pdf(reading["summary"], draft=False, **kwargs)
        self.assertIn(b"DRAFT READING", draft)
        self.assertNotIn(b"DRAFT READING", final)
        self.assertIn(b"Draft reading", draft)
        self.assertIn(b"Baseline pack", final)
        self.assertGreater(len(draft), 5000)

    def test_rainfall_defaults_to_chirps_in_api_models(self):
        self.assertEqual(main.GeoJSONRequest.model_fields["product"].default, "chirps")
        self.assertEqual(main.SubmitRequest.model_fields["product"].default, "chirps")
        self.assertEqual(main.PartnerEvidenceRequest.model_fields["product"].default, "chirps")
        self.assertNotIn(rainfall.RAINFALL_PROCESSING_VERSION, ("era5-monthly-2", "chirps-store-1"))

    def test_legacy_chirps_v2_store_is_removed(self):
        for path in (ROOT / "tools", ROOT / "tests", ROOT / "rainfall.py", ROOT / "worker.py"):
            files = [path] if path.is_file() else list(path.glob("*.py"))
            for file in files:
                if file.name == "test_trust_fixes.py":
                    continue
                text = file.read_text(encoding="utf-8", errors="ignore")
                for needle in ("CHIRPS_STORE_URI", "build_chirps_zarr", "chirps_store_refresh",
                               "chirps_store_target"):
                    self.assertNotIn(needle, text, f"{needle} still in {file}")
        self.assertFalse((ROOT / "tools" / "build_chirps_zarr.py").exists())
        self.assertFalse((ROOT / "tests" / "test_chirps_store.py").exists())
        compose = (ROOT / "docker-compose.yml").read_text()
        self.assertNotIn("CHIRPS_STORE", compose)

    def test_sources_and_licences_doc_exists_with_attribution(self):
        doc = (ROOT / "docs" / "SOURCES_AND_LICENCES.md").read_text()
        self.assertIn(CHIRPS_ATTRIBUTION, doc)
        self.assertIn("CC-BY-4.0", doc)
        self.assertIn("10.15780/G2JQ0P", doc)
        self.assertIn("10.24381/cds.adbb2d47", doc)
        self.assertIn("No endorsement", doc)


if __name__ == "__main__":
    unittest.main()
