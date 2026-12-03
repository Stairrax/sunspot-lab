import unittest
import numpy as np
from solar_motion import fit_rotation


class RotationTests(unittest.TestCase):
    def test_crosses_zero_without_false_jump(self):
        days = np.array([0, .1, .4, .7, 1.0])
        longitude = (359.8 + .5 * days) % 360
        result = fit_rotation(days, longitude)
        self.assertAlmostEqual(result['sidereal_deg_day'], 14.6844, places=10)
        self.assertLess(result['formal_se_deg_day'], 1e-10)

    def test_fixed_carrington_feature(self):
        result = fit_rotation([0, .2, .8, 1], [70, 70, 70, 70])
        self.assertAlmostEqual(result['sidereal_deg_day'], 14.1844)

    def test_invalid_times(self):
        for days in ([0, 0, 1], [1, .5, 0], [0, np.nan, 1]):
            with self.assertRaises(ValueError):
                fit_rotation(days, [1, 2, 3])


if __name__ == '__main__':
    unittest.main()
