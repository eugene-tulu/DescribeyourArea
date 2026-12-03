import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException


class AreaCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"USAGE_DIR": self.tmp.name})
        self.env.start()
        import importlib

        import rainfall

        importlib.reload(rainfall)

    def tearDown(self) -> None:
        self.env.stop()
        self.tmp.cleanup()

    def test_an_outline_round_trips_by_its_geometry_hash(self) -> None:
        import areacache

        geometry = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
        key = areacache.save(geometry, [0, 0, 1, 1])
        self.assertRegex(key, r"^[0-9a-f]{32}$")
        loaded = areacache.load(key)
        self.assertEqual(loaded["geometry"], geometry)
        self.assertEqual(loaded["bbox"], [0.0, 0.0, 1.0, 1.0])

    def test_an_unknown_or_malformed_key_is_none(self) -> None:
        import areacache

        self.assertIsNone(areacache.load("0" * 32))
        self.assertIsNone(areacache.load("not-a-key"))

    def test_a_stale_outline_is_removed_rather_than_served(self) -> None:
        import areacache

        geometry = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
        key = areacache.save(geometry, [0, 0, 1, 1])
        with patch.object(areacache.time, "time", return_value=10**12):
            self.assertIsNone(areacache.load(key))

    def test_the_tile_helper_prefers_area_key_over_a_giant_geom(self) -> None:
        import areacache
        import main

        geometry = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
        key = areacache.save(geometry, [0, 0, 1, 1])
        self.assertEqual(main._tile_geometry('{"type":"Polygon"}', key), geometry)
        with self.assertRaises(HTTPException) as caught:
            main._tile_geometry('{"type":"Polygon"}', "0" * 32)
        self.assertEqual(caught.exception.status_code, 404)
