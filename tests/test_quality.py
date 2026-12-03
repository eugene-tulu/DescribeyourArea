import unittest

from quality import aoi_quality

RECT = {
    "type": "FeatureCollection",
    "features": [{
        "type": "Feature",
        "properties": {"name": "Drawn rectangle"},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [37.28, -0.18], [37.33, -0.18],
                [37.33, -0.13], [37.28, -0.13], [37.28, -0.18],
            ]],
        },
    }],
}


class AoiQualityTests(unittest.TestCase):
    def test_a_drawn_feature_collection_is_valid_not_a_parse_error(self):
        # The rectangle tool sends a FeatureCollection. Shapely cannot parse
        # that root, so every drawn rectangle used to come back "Boundary LOW:
        # Unknown geometry type" while the analysis itself succeeded.
        quality = aoi_quality(RECT)
        self.assertEqual(quality["status"], "ok")
        self.assertTrue(quality["valid"])
        self.assertEqual(quality["vertices"], 5)
        self.assertEqual(quality["reasons"], [])

    def test_a_feature_with_one_polygon_is_still_valid(self):
        quality = aoi_quality(RECT["features"][0])
        self.assertEqual(quality["status"], "ok")
        self.assertTrue(quality["valid"])

    def test_an_empty_collection_is_refused(self):
        quality = aoi_quality({"type": "FeatureCollection", "features": []})
        self.assertEqual(quality["status"], "unavailable")
        self.assertFalse(quality["valid"])


if __name__ == "__main__":
    unittest.main()
