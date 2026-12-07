import unittest
import numpy as np
from scipy.ndimage import gaussian_filter
from area_methods import measure_areas


class AreaTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((81, 81))
        self.truth = (x - 40) ** 2 + (y - 40) ** 2 <= 15 ** 2
        self.image = gaussian_filter(np.where(self.truth, 0.4, 1.0), 1.0)

    def test_known_disk(self):
        masks, metrics, flags = measure_areas(self.image, (40, 40))
        for mask in masks.values():
            overlap = (mask & self.truth).sum() / (mask | self.truth).sum()
            self.assertGreater(overlap, 0.8)
        self.assertIn('manual_outer_boundary_review_required', flags)
        self.assertGreater(metrics['threshold_area_px'], 0)

    def test_separate_neighbor_not_in_threshold_component(self):
        image = self.image.copy()
        image[10:15, 10:15] = 0.4
        masks, _, _ = measure_areas(image, (40, 40))
        self.assertFalse(masks['threshold'][12, 12])

    def test_crop_rejected(self):
        with self.assertRaisesRegex(ValueError, 'threshold_reaches_patch_edge'):
            measure_areas(self.image[30:51, 30:51], (10, 10))

    def test_invalid_pixel_rejected(self):
        self.image[5, 5] = np.nan
        with self.assertRaisesRegex(ValueError, 'invalid_patch'):
            measure_areas(self.image, (40, 40))

    def test_bright_seed_rejected(self):
        with self.assertRaisesRegex(ValueError, 'seed_outside_foreground'):
            measure_areas(self.image, (5, 5))

    def test_dark_background_flagged(self):
        self.image[0:4, 10:20] = 0.3
        _, _, flags = measure_areas(self.image, (40, 40))
        self.assertIn('dark_structure_on_background_ring', flags)


if __name__ == '__main__':
    unittest.main()
