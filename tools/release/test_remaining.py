import unittest
from remaining import verified_stop


class StopTest(unittest.TestCase):
    def test_require_proof_before_supplement(self):
        row=dict(status='FAIL',teardown=dict(status='PASS',forced_termination=False))
        report=dict(status='FAIL',error='Joint feedback became stale: wall_feedback_timeout',
                    final_owner='HOLD',overlap_violations=0,physical_grasp='NOT_RUN',placement_status='NOT_RUN',
                    failure_handling={'hold':'PASS','paused':True})
        verified_stop(row,report)
        for change in (dict(final_owner='SERVO'),dict(overlap_violations=1),
                       dict(error='timing unknown'),dict(physical_grasp='PASS'),
                       dict(failure_handling={}),dict(status='PASS')):
            with self.assertRaises(ValueError):
                verified_stop(row,dict(report,**change))
