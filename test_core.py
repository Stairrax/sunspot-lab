import unittest
from unittest.mock import patch
from dataclasses import replace

import numpy as np

from core import ellipse_parameters, fit_ellipse, Spot, fit_carrington_speed, fit_speed, measure_centers, render


class CoreTests(unittest.TestCase):
    def test_rotated_ellipse_known_geometry(self):
        phase = np.linspace(0, 2 * np.pi, 128, endpoint=False)
        angle = 0.7
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        points = np.column_stack((8 * np.cos(phase), 3 * np.sin(phase))) @ rotation.T
        points += [43.2, 71.6]
        ellipse = fit_ellipse(points)
        np.testing.assert_allclose(ellipse_parameters(ellipse)[:4], [43.2, 71.6, 8, 3], atol=1e-8)
        self.assertLess(np.max(ellipse.residuals(points)), 1e-6)

    def test_complex_eigen_dtype(self):
        phase = np.linspace(0, 2 * np.pi, 100, endpoint=False)
        points = np.column_stack((7 * np.cos(phase), 4 * np.sin(phase))) + [30, 40]
        original = np.linalg.eig
        def complex_result(matrix):
            values, vectors = original(matrix)
            return values.astype(complex), vectors.astype(complex)
        with patch('core.np.linalg.eig', side_effect=complex_result):
            ellipse = fit_ellipse(points)
        np.testing.assert_allclose(ellipse_parameters(ellipse)[:4], [30, 40, 7, 4], atol=1e-8)

    def test_circle_complex_pair(self):
        phase = np.linspace(0, 2 * np.pi, 100, endpoint=False)
        points = np.column_stack((6 * np.cos(phase), 6 * np.sin(phase))) + [40, 50]
        original = np.linalg.eig
        def complex_pair(matrix):
            values, vectors = original(matrix)
            values, vectors = values.astype(complex), vectors.astype(complex)
            rejected = [i for i in range(3)
                        if (4 * vectors[0, i] * vectors[2, i] - vectors[1, i] ** 2).real <= 0]
            for i, sign in zip(rejected, (-1, 1)):
                values[i] += sign * 1e-7j
                vectors[:, i] += sign * 1e-7j
            return values, vectors
        with patch('core.np.linalg.eig', side_effect=complex_pair):
            ellipse = fit_ellipse(points)
        np.testing.assert_allclose(ellipse_parameters(ellipse)[:4], [40, 50, 6, 6], atol=1e-8)

    def test_ellipse_failure_preserves_other_methods(self):
        image, truth = render(Spot(), 0, np.random.default_rng(1), noise=0)
        with patch('core.fit_ellipse', side_effect=np.linalg.LinAlgError('singular')):
            centers, area, reason = measure_centers(image)
        self.assertEqual(set(centers), {'mask', 'darkness'})
        self.assertEqual(reason, 'ellipse_fit_failed')

    def test_known_signed_speed(self):
        times = np.array([0, 0.25, 0.75, 2, 4])
        for speed in (-2, 0, 2):
            self.assertAlmostEqual(fit_speed(times, 17 + speed * times)['speed'], speed)

    def test_longitude_wrap(self):
        times = np.arange(5.0)
        for drift in (-0.8, 0, 0.8):
            longitude = (359 + drift * times) % 360
            self.assertAlmostEqual(fit_carrington_speed(times, longitude)['speed'],
                                   14.1844 + drift, places=10)

    def test_reject_bad_track(self):
        with self.assertRaises(ValueError):
            fit_speed([0, 1, 1, 2, 3], [1, 2, 3, 4, 5])
        with self.assertRaises(ValueError):
            fit_speed([0, 1], [1, 2])

    def test_empty_and_boundary_images(self):
        with self.assertRaises(ValueError):
            measure_centers(np.ones((32, 32)))
        image = np.ones((32, 32))
        image[:8, :8] = 0.3
        with self.assertRaises(ValueError):
            measure_centers(image)

    def test_two_objects_rejected(self):
        image = np.ones((64, 64))
        image[10:20, 10:20] = 0.3
        image[40:50, 40:50] = 0.3
        with self.assertRaises(ValueError):
            measure_centers(image)

    def test_stable_image_velocity(self):
        times = np.linspace(0, 3.8, 17)
        values = {name: [] for name in ('mask', 'darkness', 'ellipse')}
        for time in times:
            image, truth = render(replace(Spot(), speed=1.73), time, np.random.default_rng(1), noise=0)
            centers, area, reason = measure_centers(image)
            self.assertEqual(reason, '')
            for name, point in centers.items():
                self.assertLess(np.linalg.norm(np.array(point) - truth), 0.25)
                values[name].append(point[0])
        for values_for_method in values.values():
            self.assertLess(abs(fit_speed(times, values_for_method)['speed'] - 1.73), 0.03)

    def test_asymmetry_reverses_center_bias(self):
        shifts = []
        for sign in (-1, 1):
            spot = replace(Spot(), start_x=64, start_y=64, speed=0, asymmetry=sign * 0.7)
            image, truth = render(spot, 4, np.random.default_rng(2), noise=0)
            centers, area, reason = measure_centers(image)
            shifts.append(centers['darkness'][0] - truth[0])
        self.assertGreater(abs(shifts[0]), 0.2)
        self.assertAlmostEqual(shifts[0], -shifts[1], places=5)

    def test_render_resolution_convergence(self):
        centers = []
        for samples in (4, 8):
            image, truth = render(Spot(), 1.25, np.random.default_rng(2), samples=samples, noise=0)
            centers.append(measure_centers(image)[0]['darkness'])
        self.assertLess(np.linalg.norm(np.array(centers[0]) - centers[1]), 0.03)


if __name__ == '__main__':
    unittest.main()
