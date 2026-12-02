import unittest

import numpy as np
from scipy.stats import ttest_ind

from run_false_positives import METHODS, compare_groups, family_decision, summarize_decisions


class FalsePositiveTests(unittest.TestCase):
    def test_welch_matches_scipy_with_unequal_variances(self):
        small = np.array([1.91, 2.01, 2.04, 1.98, 2.03])
        large = np.array([1.2, 2.8, 2.7, 1.3, 2.7])
        result = compare_groups(small, large, 5)
        reference = ttest_ind(large, small, equal_var=False)
        self.assertEqual(result['status'], 'ok')
        self.assertAlmostEqual(result['pvalue'], reference.pvalue, places=12)
        self.assertAlmostEqual(result['delta'], large.mean() - small.mean())
        self.assertEqual(result['detected'], result['ci_low'] > 0 or result['ci_high'] < 0)

    def test_swapping_groups_reverses_difference(self):
        small = [1.8, 2.1, 1.9, 2.0, 2.2]
        large = [2.3, 2.7, 2.4, 2.5, 2.6]
        first = compare_groups(small, large, 5)
        reverse = compare_groups(large, small, 5)
        self.assertAlmostEqual(first['delta'], -reverse['delta'])
        self.assertAlmostEqual(first['pvalue'], reverse['pvalue'])
        self.assertAlmostEqual(first['ci_low'], -reverse['ci_high'])

    def test_missing_tracks_do_not_count_as_negative(self):
        result = compare_groups([1, 2, 3], [1, 2, 3, 4, 5], 5)
        self.assertEqual(result['status'], 'incomplete_sample')
        summary = summarize_decisions([True, False, None])
        self.assertEqual(summary['valid'], 2)
        self.assertEqual(summary['invalid'], 1)
        self.assertEqual(summary['rate'], 0.5)
        self.assertAlmostEqual(summary['all_attempts_lower'], 1/3)
        self.assertAlmostEqual(summary['all_attempts_upper'], 2/3)

    def test_zero_variance_is_not_silent_success(self):
        self.assertEqual(compare_groups([2]*5, [2]*5, 5)['status'], 'zero_variance')

    def test_exact_interval_remains_nonzero_after_zero_detections(self):
        result = summarize_decisions([False] * 20)
        self.assertEqual(result['rate'], 0)
        self.assertEqual(result['ci_low'], 0)
        self.assertAlmostEqual(result['ci_high'], 1 - 0.025 ** (1/20), places=10)
        self.assertIsNone(summarize_decisions([None])['rate'])

    def test_family_rule_and_bonferroni(self):
        tests = {method: dict(status='ok', pvalue=0.03) for method in METHODS}
        self.assertTrue(family_decision(tests))
        self.assertFalse(family_decision(tests, adjusted=True))
        tests['ellipse']['status'] = 'incomplete_sample'
        self.assertIsNone(family_decision(tests))

    def test_statistical_null_calibration_sanity(self):
        rng = np.random.default_rng(47)
        detected = []
        for _ in range(2000):
            small = rng.normal(2, 0.25, 40)
            large = rng.normal(2, 0.75, 40)
            detected.append(compare_groups(small, large, 40)['detected'])
        self.assertGreater(np.mean(detected), 0.025)
        self.assertLess(np.mean(detected), 0.075)


if __name__ == '__main__':
    unittest.main()
