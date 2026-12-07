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

    def test_penumbra_marker_crosses_inner_gradient(self):
        y, x = np.indices((81, 81))
        r = np.hypot(x - 40, y - 40)
        truth = r <= 20
        image = gaussian_filter(np.where(r <= 8, 0.2, np.where(truth, 0.75, 1.0)), 1.0)
        small, _, _ = measure_areas(image, (40, 40))
        wide, _, flags = measure_areas(image, (40, 40), foreground_mask=r <= 12)
        self.assertLess(small['watershed'].sum(), truth.sum() / 2)
        self.assertGreater((wide['watershed'] & truth).sum() / (wide['watershed'] | truth).sum(), 0.9)
        self.assertIn('manual_foreground_marker', flags)

    def test_manual_watershed_does_not_depend_on_comparison_threshold(self):
        y, x = np.indices((81, 81))
        r = np.hypot(x - 40, y - 40)
        image = gaussian_filter(np.where(r <= 8, 0.2, np.where(r <= 20, 0.75, 1.0)), 1.0)
        low, _, _ = measure_areas(image, (40, 40), threshold=0.6, foreground_mask=r <= 12)
        high, _, _ = measure_areas(image, (40, 40), threshold=0.9, foreground_mask=r <= 12)
        self.assertTrue(np.array_equal(low['watershed'], high['watershed']))
        self.assertFalse(np.array_equal(low['threshold'], high['threshold']))

    def test_disconnected_foreground_rejected(self):
        foreground = np.zeros_like(self.truth)
        foreground[40, 40] = True
        foreground[20, 20] = True
        with self.assertRaisesRegex(ValueError, 'foreground_must_be_connected'):
            measure_areas(self.image, (40, 40), foreground_mask=foreground)

    def test_foreground_edge_rejected(self):
        foreground = np.zeros_like(self.truth)
        foreground[:41, 40] = True
        with self.assertRaisesRegex(ValueError, 'foreground_marker_touches_edge'):
            measure_areas(self.image, (40, 40), foreground_mask=foreground)

    def test_wrong_foreground_type_rejected(self):
        with self.assertRaisesRegex(ValueError, 'invalid_foreground_mask'):
            measure_areas(self.image, (40, 40), foreground_mask=self.truth.astype(float))

    def test_noninteger_seed_rejected(self):
        with self.assertRaisesRegex(ValueError, 'invalid_seed'):
            measure_areas(self.image, (40.5, 40))


if __name__ == '__main__':
    unittest.main()
