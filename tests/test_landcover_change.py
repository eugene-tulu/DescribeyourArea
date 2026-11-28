import unittest

import numpy as np

import indicators


class LandcoverChangeTests(unittest.TestCase):
    def test_transitions_are_counted_on_the_aligned_grid(self):
        before = np.full((4, 4), 11, dtype="uint8")
        after = before.copy()
        after[0, 0] = 2
        after[1, 1] = 5
        after[2, 2] = 7
        mask = np.ones((4, 4), dtype=bool)
        result = indicators._landcover_change_summary(before, after, mask, 2017, 2023, 250)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["changed_pct"], 18.75)
        self.assertAlmostEqual(result["changed_area_km2"], 0.19, places=2)
        pairs = {(row["from_code"], row["to_code"]) for row in result["transitions"]}
        self.assertIn((11, 2), pairs)
        self.assertIn((11, 5), pairs)
        self.assertIn((11, 7), pairs)

    def test_no_aligned_pixels_is_not_silently_a_zero_change(self):
        grid = np.zeros((2, 2), dtype="uint8")
        result = indicators._landcover_change_summary(
            grid, grid, np.ones((2, 2), dtype=bool), 2017, 2023, 250,
        )
        self.assertEqual(result["status"], "unavailable")
