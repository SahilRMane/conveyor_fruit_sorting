import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from quiet import wait

HERE = Path(__file__).resolve().parent


class SchedulingTests(unittest.TestCase):
    def test_idle_resets_on_either_resource(self):
        for busy_cpu,busy_gpu in [(50,0),(0,90)]:
            with patch('quiet.time.sleep'), patch('quiet.time.monotonic',side_effect=[0,0,3,3,6,6,9,9,12]), \
                 patch('quiet.counters',side_effect=[(0,0),(100,100),(200,200-busy_cpu),
                                                    (300,300-busy_cpu),(400,400-busy_cpu)]), \
                 patch('quiet.gpu',side_effect=[0,busy_gpu,0,0]) as gpu:
                wait(6,30)
                self.assertEqual(gpu.call_count,4)

    def test_busy_host_times_out(self):
        with patch('quiet.time.monotonic',side_effect=[0,11]):
            with self.assertRaises(TimeoutError):
                wait(3,10)

    def test_wrapper_affinity_and_cleanup(self):
        cores = sorted(os.sched_getaffinity(0))
        if len(cores)<2:
            self.skipTest('Needs two CPUs')
        with tempfile.TemporaryDirectory() as root:
            ros = Path(root)/'ros2'
            ros.write_text('#!/bin/sh\ngrep Cpus_allowed_list /proc/self/status\n')
            ros.chmod(0o700)
            env = dict(os.environ,PATH=root+':'+os.environ['PATH'],TMPDIR=root,
                       SORTING_SIM_CPUS=str(cores[0]),SORTING_POLICY_CPUS=str(cores[1]))
            command = ['bash',str(HERE/'scheduled.sh'),'-c',
                       'import os,subprocess; print(os.sched_getaffinity(0),flush=True); subprocess.run(["ros2"],check=True)']
            output = subprocess.check_output(command,text=True,env=env).splitlines()
            self.assertEqual(output[0],str({cores[1]}))
            self.assertEqual(output[1].split()[-1],str(cores[0]))
            self.assertEqual(list(Path(root).iterdir()),[ros])
