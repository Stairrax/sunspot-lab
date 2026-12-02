import unittest

from run_random_directions import summarize


class SummaryTests(unittest.TestCase):
    def test_opposite_errors_cancel_mean_but_not_scatter(self):
        summary = summarize([-0.7, 0.7] * 20)
        self.assertAlmostEqual(summary['mean_error'], 0)
        self.assertGreater(summary['sd_error'], 0.7)
        self.assertAlmostEqual(summary['rmse'], 0.7)
        self.assertLess(summary['mean_ci_low'], 0)
        self.assertGreater(summary['mean_ci_high'], 0)

    def test_same_direction_keeps_bias(self):
        summary = summarize([-0.7] * 40)
        self.assertAlmostEqual(summary['mean_error'], -0.7)
        self.assertAlmostEqual(summary['sd_error'], 0)

    def test_reject_single_track(self):
        with self.assertRaises(ValueError):
            summarize([0.2])


if __name__ == '__main__':
    unittest.main()
