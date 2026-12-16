"""Regression tests for the public tile routes.

The sync NDVI route used to validate a ``year`` that was never a parameter, so
every request raised NameError before the raster check. These tests pin the
status codes callers should see for malformed input and a missing raster.
"""

import unittest

from fastapi.testclient import TestClient

import main

SYNC_KEY = "0123456789abcdef0123456789abcdef"


class SyncTileRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)

    def test_sync_ndvi_missing_raster_returns_404_not_500(self):
        response = self.client.get(f"/tiles/sync/{SYNC_KEY}/ndvi/0/0/0.png")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "NDVI raster not computed for this area")

    def test_sync_ndvi_rejects_bad_key(self):
        response = self.client.get("/tiles/sync/not-a-key/ndvi/0/0/0.png")
        self.assertEqual(response.status_code, 422)

    def test_sync_ndvi_rejects_bad_tile_index(self):
        response = self.client.get(f"/tiles/sync/{SYNC_KEY}/ndvi/30/0/0.png")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()