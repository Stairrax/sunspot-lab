import unittest

import numpy as np

from run_hmi_pilot import candidates, normalize_disk


class PilotTests(unittest.TestCase):
    def test_normalization_and_centers(self):
        y, x = np.mgrid[:512, :512]
        radius = np.sqrt((x - 255.5) ** 2 + (y - 255.5) ** 2) / 240
        background = 10000 * (1 - 0.3 * radius ** 2)
        q = ((x - 280.3) ** 2 + (y - 260.7) ** 2) / 8 ** 2
        image = background * (1 - 0.75 * np.exp(-q / 2))
        norm, allowed, _, _ = normalize_disk(image, 255.5, 255.5, 240, 240)
        self.assertAlmostEqual(float(np.median(norm[allowed & (q > 25)])), 1, places=2)
        results = list(candidates(norm, allowed))
        self.assertEqual(len(results), 1)
        row, _, centers, status = results[0]
        self.assertEqual(status, 'ok')
        for cx, cy in centers.values():
            self.assertLess(abs(cx + row['x0'] - 280.3), 0.2)
            self.assertLess(abs(cy + row['y0'] - 260.7), 0.2)

    def test_neighbors_are_not_merged(self):
        image = np.ones((100, 100))
        image[40:46, 40:46] = 0.4
        image[40:46, 52:58] = 0.4
        results = list(candidates(image, np.ones_like(image, dtype=bool)))
        self.assertEqual(len(results), 2)
        self.assertTrue(all(not centers for _, _, centers, _ in results))

    def test_nan_patch_is_rejected(self):
        image = np.ones((100, 100))
        image[40:46, 40:46] = 0.4
        image[35, 35] = np.nan
        result = list(candidates(image, np.isfinite(image)))[0]
        self.assertEqual(result[3], 'invalid_pixels_or_radial_boundary')

    def test_empty_field(self):
        image = np.ones((100, 100))
        self.assertEqual(list(candidates(image, np.ones_like(image, dtype=bool))), [])

    def test_invalid_background(self):
        with self.assertRaises(ValueError):
            normalize_disk(np.zeros((512, 512)), 256, 256, 240, 240)


if __name__ == '__main__':
    unittest.main()
