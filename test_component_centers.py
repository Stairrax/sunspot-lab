import unittest

import numpy as np

from component_centers import measure_component
from core import measure_centers


class ComponentTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:80, :80]
        self.image = 1 - .7 * np.exp(-((x-25)**2+(y-40)**2)/50)

    def test_isolated_matches_original(self):
        old, area, _ = measure_centers(self.image)
        new, selected_area, info = measure_component(self.image, (25,40))
        self.assertEqual(area, selected_area)
        self.assertEqual(old, new)
        self.assertFalse(info['has_resolved_neighbors'])

    def test_neighbor_does_not_move_selected_center(self):
        original, _, _ = measure_component(self.image, (25,40))
        self.image[35:42,55:62] = .3
        with self.assertRaises(ValueError):
            measure_centers(self.image)
        measured, _, info = measure_component(self.image, (25,40))
        self.assertEqual(original, measured)
        self.assertEqual(info['neighbor_areas_px'], [49])

    def test_background_seed_is_rejected(self):
        with self.assertRaises(ValueError):
            measure_component(self.image, (0,0))

    def test_boundary_component_is_rejected(self):
        self.image[:,0:5] = .2
        with self.assertRaises(ValueError):
            measure_component(self.image, (2,40))

    def test_invalid_seed_is_rejected(self):
        for seed in ((np.nan, 1), (-2,1), (80,1)):
            with self.assertRaises(ValueError):
                measure_component(self.image, seed)

    def test_small_component_is_rejected(self):
        self.image[3:5,3:5] = .2
        with self.assertRaises(ValueError):
            measure_component(self.image, (3,3))


if __name__ == '__main__':
    unittest.main()
