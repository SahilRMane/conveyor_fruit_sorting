import unittest
from inbound import configure, inbound_cases, verify_inbound


class InboundTests(unittest.TestCase):
    def test_far_end_cases(self):
        cases = [dict(arrival=a, fixture=c+'_clear') for a in ('late', 'upstream')
                 for c in ('green', 'red')]
        rows = inbound_cases(cases)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r['inbound'] and r['expected_action']=='PICK_PLACE' for r in rows))
        config = {}
        configure(config)
        self.assertLess(config['belt_speed_m_s'], 0)
        self.assertLess(config['exit_x_m'], config['assess_trigger_x_m'])

    def test_direction_is_measured_independently(self):
        rows = [dict(sim_time=i+1, tray_xyz=[.73-.002*i, 0., .306], tray_vx_m_s=-.002,
                     support_force_N=8.) for i in range(100)]
        self.assertEqual(verify_inbound(rows, 0, 101_000_000_000)['status'], 'PASS')
        rows[50]['tray_vx_m_s'] = 0.
        with self.assertRaises(ValueError):
            verify_inbound(rows, 0, 101_000_000_000)
