import unittest
from conditions import telemetry
from stress import plan, trial


class StressTests(unittest.TestCase):
    def test_budget_and_freshness(self):
        design = plan()
        for mode in design['modes']:
            self.assertEqual(trial(design['cases'][-1], mode)['reason'], 'deadline')
            self.assertEqual(trial(design['cases'][0], mode)['samples'], 100)
            self.assertEqual(trial(design['cases'][20], mode)['status'], 'STOP')

    def test_seed_replay(self):
        case = plan()['cases'][10]
        self.assertEqual(trial(case, 'recovery'), trial(case, 'recovery'))

    def test_units(self):
        samples = [dict(time_ns=i, saturated=bool(i), camera_capture_age_s=.04,
                        command_compute_us=i, sigma_xy_m=.002, sigma_velocity_m_s=.001,
                        linear_m_s=[.003, .004, 0.]) for i in range(2)]
        stats = telemetry(samples)
        self.assertEqual(stats['peak_linear_mm_s'], 5.)
        self.assertEqual(stats['sigma_xy_mm_p95'], 2.)
        self.assertEqual(stats['saturation_fraction'], .5)
        with self.assertRaises(ValueError):
            telemetry(samples[::-1])
