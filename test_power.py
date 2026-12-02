import unittest

import numpy as np

from core import Spot, fit_speed, measure_centers, render
from power_core import render_fast
from run_false_positives import run_trial as run_null_trial
from run_power import EFFECTS, detection_summary, measure_track, run_trial


class PowerTests(unittest.TestCase):
    def test_images_match_reference_across_settings(self):
        rng = np.random.default_rng(508)
        for case in range(48):
            spot = Spot(radius=float(rng.choice([5, 9, 14])), speed=float(rng.uniform(1.6,2.4)),
                        start_x=float(rng.uniform(0,80)), start_y=float(rng.uniform(0,110)),
                        asymmetry=float(rng.uniform(-.8,.8)), growth=float(rng.uniform(-.3,.5)),
                        axis_ratio=float(rng.uniform(.7,1.4)), y_speed=.1)
            moment=float(rng.uniform(0,4))
            options=dict(samples=1 if case % 3 == 0 else 4,
                         blur=0 if case % 4 == 0 else .6, noise=0 if case % 2 else .002)
            original, truth = render(spot,moment,np.random.default_rng(case),**options)
            fast, fast_truth = render_fast(spot,moment,np.random.default_rng(case),**options)
            self.assertEqual(truth,fast_truth)
            np.testing.assert_allclose(original,fast,rtol=0,atol=2e-14)
            np.testing.assert_array_equal(original < .65, fast < .65)

    def test_rotated_profiles_use_reference(self):
        spot=Spot(angle=.7, axis_ratio=.6,asymmetry=.7)
        first,_=render(spot,3,np.random.default_rng(8))
        second,_=render_fast(spot,3,np.random.default_rng(8))
        np.testing.assert_array_equal(first,second)

    def test_full_tracks_centers_and_speeds_match(self):
        for radius in (5,14):
            for speed in (1.8,2.4):
                for sign in (-1,1):
                    spot=Spot(radius=radius,speed=speed,asymmetry=.7*sign)
                    times=np.linspace(0,4,17)
                    positions=[{m:[] for m in ('mask','darkness','ellipse')} for _ in range(2)]
                    generators=[np.random.default_rng(59),np.random.default_rng(59)]
                    for moment in times:
                        measurements=[]
                        for index,function in enumerate((render,render_fast)):
                            image,_=function(spot,moment,generators[index])
                            centers,area,reason=measure_centers(image)
                            self.assertFalse(reason)
                            measurements.append((centers,area))
                            for method,center in centers.items():
                                positions[index][method].append(center[0])
                        self.assertEqual(measurements[0][1],measurements[1][1])
                        for method in positions[0]:
                            np.testing.assert_allclose(measurements[0][0][method],measurements[1][0][method],atol=1e-11,rtol=0)
                    for method in positions[0]:
                        first=fit_speed(times,positions[0][method])['speed']
                        second=fit_speed(times,positions[1][method])['speed']
                        self.assertAlmostEqual(first,second,places=11)

    def test_injected_speed_is_in_images(self):
        times=np.linspace(0,4,17)
        for speed in (2,2.1,2.2,2.4):
            x=[]
            for frame,moment in enumerate(times):
                image,_=render_fast(Spot(radius=14,speed=speed),moment,np.random.default_rng(frame))
                centers,_,_=measure_centers(image)
                x.append(centers['darkness'][0])
            self.assertLess(abs(fit_speed(times,x)['speed']-speed),.01)

    def test_new_null_matches_previous_pipeline(self):
        settings=dict(seed=20261125,per_group=5,backend='fast',scenario='random_sign')
        old=run_null_trial(0,settings)
        new=run_trial(0,settings)
        for test in new['tests']:
            if test['delta_true']==0:
                reference=old['tests'][test['method']]
                for field in ('delta','standard_error','pvalue','ci_low','ci_high'):
                    self.assertAlmostEqual(test[field],reference[field],places=10)
        self.assertEqual(len(new['tracks']),5*5*3)
        self.assertEqual(len(new['tests']),len(EFFECTS)*3)

    def test_shared_scenes_and_correct_true_speed(self):
        settings=dict(seed=7,per_group=5,backend='fast')
        small,_=measure_track(0,0,0,0,settings)
        zero,_=measure_track(0,1,0,0,settings)
        positive,_=measure_track(0,1,0,.2,settings)
        self.assertEqual(small[0]['true_speed'],2)
        self.assertEqual(positive[0]['true_speed'],2.2)
        for field in ('sign','start_x','start_y'):
            self.assertEqual(zero[0][field],positive[0][field])
        self.assertNotEqual(small[0]['start_x'],positive[0]['start_x'])

    def test_power_summary_keeps_direction_and_coverage_separate(self):
        tests=[dict(status='ok',delta_true=.2,delta=.3,error=.1,detected=True,covers_truth=True,
                    correct_direction_detected=True,wrong_direction_detected=False),
               dict(status='ok',delta_true=.2,delta=-.3,error=-.5,detected=True,covers_truth=False,
                    correct_direction_detected=False,wrong_direction_detected=True),
               dict(status='incomplete_sample')]
        result=detection_summary(tests)
        self.assertEqual(result['valid'],2)
        self.assertEqual(result['invalid'],1)
        self.assertEqual(result['rate'],1)
        self.assertEqual(result['correct_direction_rate'],.5)
        self.assertEqual(result['wrong_direction_count'],1)
        self.assertEqual(result['coverage'],.5)
        self.assertAlmostEqual(result['bias'],-.2)

    def test_zero_effect_has_no_directional_power(self):
        test=dict(status='ok',delta_true=0,delta=.1,error=.1,detected=False,covers_truth=True)
        result=detection_summary([test])
        self.assertEqual(result['rate'],0)
        self.assertIsNone(result['correct_direction_rate'])
        self.assertIsNone(result['sd_delta'])


if __name__ == '__main__':
    unittest.main()
