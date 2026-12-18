"""Standard library checks for the controller, held-out design and batch runner."""
from contextlib import redirect_stdout
import io
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ('src/sorting_supervisor/scripts', 'tools/control_comparison',
                                        'tools/M5D-live-selector', 'tools/M5F-seeded-selector')]
from predictive_control import intercept, Reacquisition
from conditions import MODES, comparison, design, metrics, variant
from calibrate_poses import calibrate
import run_seeded_m5 as batch


class PredictiveTests(unittest.TestCase):
    def command(self, **kw):
        args = dict(target=(.55, 0., .6), feedforward=(.001, 0., 0.), hand=(.55, 0., .6),
                    velocity=(.001, 0., 0.), vertical=-.01, speed_limit=.049, slack_s=1.,
                    x_bounds=(.48, .75), y_limit=.02)
        return intercept(**dict(args, **kw))

    def test_exact_tracking_and_delay(self):
        self.assertEqual(self.command(), (.001, 0., -.01))
        self.assertGreater(self.command(velocity=None)[0], .001)
        self.assertLess(self.command(velocity=(.02, 0., 0.))[0], .001)

    def test_saturated_command_preserves_vertical(self):
        u = self.command(hand=(.48, .02, .6), vertical=.04)
        self.assertAlmostEqual(math.hypot(*u), .049)
        self.assertEqual(u[2], .04)
        self.assertLess(u[1], 0.)

    def test_delayed_closed_loop(self):
        for speed in (.001, .03):
            x, hand, velocity, queued = .535, .55, 0., [0., 0.]
            for _ in range(100):
                u = self.command(target=(x, 0., .6), hand=(hand, 0., .6), velocity=(velocity, 0., 0.),
                                 feedforward=(speed, 0., 0.), vertical=0.)
                queued.append(u[0])
                velocity = queued.pop(0)
                hand += .02 * velocity
                x += .02 * speed
            self.assertLess(abs(x-hand), .0001)

    def test_invalid_or_infeasible(self):
        for kw in (dict(target=(.7499, 0., .6)), dict(feedforward=(0., .1, 0.)),
                   dict(velocity=(math.nan, 0., 0.)), dict(hand=(0.,)), dict(slack_s=.28),
                   dict(vertical=-.05), dict(speed_limit=math.inf)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.command(**kw)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.r = Reacquisition()

    def tick(self, now, capture, wall=None, deadline=2000):
        return self.r.brake(*(t*1_000_000 for t in (now, now if wall is None else wall, capture, deadline)))

    def test_one_attempt_requires_distinct_recent_capture(self):
        self.assertFalse(self.tick(990, 910))
        self.assertTrue(self.tick(1000, 910))
        self.assertTrue(self.tick(1010, 910))
        self.assertTrue(self.tick(1020, 950))
        self.assertFalse(self.tick(1040, 1000))
        self.assertEqual(self.r.paused_ns, 40_000_000)
        self.assertEqual(self.r.events[0]['status'], 'RESUMED')
        with self.assertRaises(ValueError):
            self.tick(1090, 1000)

    def test_no_attempt_on_bad_feedback_or_deadline(self):
        for stamp in (850, 1001, 0):
            with self.assertRaises(ValueError):
                self.tick(1000, stamp)
        with self.assertRaises(ValueError):
            self.tick(1000, 910, deadline=1160)
        self.assertFalse(self.r.events)

    def test_expiry_and_backwards_clocks(self):
        for now, capture, wall in ((1160, 1150, 1050), (1010, 1000, 1160),
                                   (999, 980, 1010), (1010, 980, 999), (1010, 905, 1010)):
            self.r = Reacquisition()
            self.tick(1000, 910)
            with self.assertRaises(ValueError):
                self.tick(now, capture, wall)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.base = [dict(c, scene='scene.xml', scene_sha256='abc') for c in batch.schedule(42)]
        self.rows = design(self.base, True)

    def test_demo_exercises_recovery_without_physics(self):
        from demo import trial
        self.assertEqual(trial('recovery', False)['recoveries'], [])
        self.assertEqual(trial('recovery', True)['recoveries'][0]['status'], 'RESUMED')
        self.assertEqual(trial('predictive', True)['brakes'], 0)

    def test_regeneration_preview_never_calls_ros(self):
        from rebuild import rebuild
        preview = io.StringIO()
        with patch('rebuild.subprocess.run') as run, patch('rebuild.pilot') as pilot, redirect_stdout(preview):
            rebuild(self.folder/'new', True)
        run.assert_not_called()
        pilot.assert_not_called()
        self.assertFalse((self.folder/'new').exists())
        self.assertIn('[33]', preview.getvalue())
        self.assertIn('--calibrate-poses', preview.getvalue())

    def test_matched_safe_exit_needs_isolation_and_reset(self):
        from benchmark import execute
        from types import SimpleNamespace
        case = next(c for c in self.rows if c['expected_action'] == 'PICK_PLACE')
        frozen = dict(installed_manifest={}, suite_sha256='suite', selector_sha256='model')
        report = dict(case, **frozen, checkpoint='matched-episode', case_index=case['index'],
                      status='PASS', acceptance_passed=True, camera_only=True, action='PASS',
                      policy_path='unresolved', final_reset_status='PASS', final_hold_status='PASS',
                      final_owner='HOLD', overlap_violations=0, physical_grasp='NOT_RUN',
                      placement_status='NOT_RUN', pass_physical=dict(status='PASS', exit_verified=True,
                                                                    no_arm_commands_after_decision=True))
        for field in ('timing', 'image_evidence', 'runtime_configuration', 'planning_configuration',
                      'inspection_isolation', 'pickup_isolation', 'reset'):
            report[field] = dict(status='PASS')

        def simulate(args, expected, out, manifest, *, evaluate, launch_for):
            return dict(miss=evaluate(report, expected, manifest))

        with patch.object(batch, 'run_case', simulate):
            args = SimpleNamespace(profile='held-out')
            self.assertTrue(execute(args, case, self.folder, frozen)['miss'])
            for field in ('reset', 'pickup_isolation', 'pass_physical'):
                with patch.dict(report[field], status='FAIL'), self.assertRaises(ValueError):
                    execute(args, case, self.folder, frozen)
            with patch.dict(report, control_mode='unknown'), self.assertRaises(ValueError):
                execute(args, case, self.folder, frozen)

    def test_freeze_binds_all_33_trials_and_rejects_modified_props(self):
        from benchmark import freeze
        from copy import deepcopy
        from types import SimpleNamespace
        root = self.folder
        suite = root / 'suite'
        suite.mkdir()
        (root/'inspection').mkdir()
        for folder in (root, root/'inspection'):
            batch.write_json(folder/'preflight.json', {})
        for name in ('left', 'right', 'late'):
            (suite/name).mkdir()
            batch.write_json(suite/name/'summary.json', {})
        dummy = str(root/'preflight.json')
        batch.write_json(suite/'suite.json', dict(preflight=str(root), poses=dummy, selector=dummy,
                                                  m5b_helper=dummy, cases=dict(right=dict(files={}))))
        cases = self.base + [dict(self.base[0], fixture='green_right_reveal', arrival='upstream')]
        reports = []
        for i, case in enumerate(cases):
            color = case['fixture'].split('_')[0]
            scene = root / f'scene-{color}.xml'
            props = root / f'props-{color}.xml'
            original = ROOT / f'src/sorting_description/mujoco/static_grasp/props_camera_m3c_{color}_covered.xml'
            props.write_bytes(original.read_bytes())
            scene.write_text(f'<mujoco><include file="{props}"/></mujoco>')
            case.update(scene=str(scene), scene_sha256=batch.sha(scene))
            path = root / f'proof-{i}.json'
            batch.write_json(path, dict(index=i))
            reports.append(dict(status='PASS', teardown=dict(status='PASS'),
                                report_path=str(path), report_sha256=batch.sha(path)))
        prior = dict(inputs={}, cases=cases)
        batch.write_json(root/'manifest.json', prior)
        batch.write_json(root/'summary.json', dict(status='PASS', learned_seeded_batch_passed=True,
                         manifest_sha256=batch.sha(root/'manifest.json'), cases=reports))
        args = SimpleNamespace(suite_dir=suite, m5f_dir=root, plan_dir=root/'plan', profile='held-out')
        args.plan_dir.mkdir()
        with patch.object(batch, 'manifest', side_effect=lambda _: deepcopy(prior)), \
                patch.object(batch, 'check_episode', return_value=False):
            plan = freeze(args, True)
            self.assertEqual(len(plan['cases']), 33)
            self.assertEqual(plan, freeze(args, False))
            next(args.plan_dir.glob('*/props-*.xml')).write_text('changed')
            with self.assertRaisesRegex(ValueError, 'input differs'):
                freeze(args, False)

    def test_repeatable_matched_design(self):
        self.assertEqual(self.rows, design(reversed(self.base), True))
        self.assertEqual(len({r['appearance_seed'] for r in self.rows}), 10)
        self.assertTrue(all(r['appearance_seed'] is None for r in design(self.base, False)))
        self.assertEqual([r['index'] for r in self.rows], list(range(1, 31)))

    def test_only_skin_changes(self):
        for label in ('red', 'green'):
            original = ROOT / f'src/sorting_description/mujoco/static_grasp/props_camera_m3c_{label}_covered.xml'
            props = self.folder / f'props-{label}.xml'
            props.write_bytes(original.read_bytes())
            source = self.folder / f'scene-{label}.xml'
            source.write_text(f'<mujoco><include file="{props}"/></mujoco>')
            case = dict(source_scene=str(source), fixture=label+'_covered', appearance_seed=72)
            out = self.folder / 'held'
            files = variant(case, out)
            self.assertEqual(files, variant(case, out))
            new = ET.fromstring(files[out / props.name])
            old = ET.parse(props).getroot()
            skin = ".//geom[@name='fruit_class_skin']"
            rgb = list(map(float, new.find(skin).get('rgba').split()))
            self.assertLess(max(rgb[:3]), .68)
            self.assertGreater(min(rgb[:3]), .11)
            self.assertEqual(rgb.index(max(rgb[:3])), int(label == 'green'))
            new.find(skin).set('rgba', old.find(skin).get('rgba'))
            self.assertEqual(ET.tostring(new), ET.tostring(old))

    def test_metrics_require_commands_and_complete_recovery(self):
        proof = dict(mode='recovery', commands=10, brakes=1, recoveries=[])
        report = dict(action='PICK_PLACE', physical=dict(pickup=dict(
            status='PASS', true_closure_position_error_m=[.0002, .0003, .0001])), controller=dict(interception=proof,
                events=[dict(phase='moving_pregrasp', time_ns=1), dict(phase='close', time_ns=2_000_000_001)], trace=[
            dict(phase='track', position_error_m=[.003, .004, .1], time_ns=10,
                 camera_capture_age_s=.04, command_compute_us=12., sigma_xy_m=.001,
                 sigma_velocity_m_s=.002, saturated=True, linear_m_s=[.01, 0., 0.])]))
        with self.assertRaises(ValueError):
            metrics(report, 'recovery')
        proof['recoveries'].append(dict(status='RESUMED', capture_ns=1, resume_capture_ns=2,
                                         elapsed_ns=100, elapsed_wall_ns=100))
        self.assertAlmostEqual(metrics(report, 'recovery')['tracking_rms_mm'], 5.)
        for mode in ('baseline', 'predictive'):
            with self.assertRaises(ValueError):
                metrics(report, mode)
        proof['commands'] = 0
        with self.assertRaises(ValueError):
            metrics(report, 'recovery')

    def test_paired_deltas_exclude_misses(self):
        rows = [dict(r, status='PASS', action='PICK_PLACE', closure_xy_mm=.8, tracking_rms_mm=MODES.index(r['control_mode']))
                for r in self.rows[:3]]
        self.assertEqual(comparison(rows)['tracking_delta_vs_baseline_mm'][0]['predictive'], 1.)
        rows[0].update(status='FAIL', safe_policy_miss=True, action='PASS')
        summary = comparison(rows)
        self.assertEqual(summary['matched_sort_count'], 0)
        self.assertEqual(summary['by_mode'][rows[0]['control_mode']]['safe_misses'], 1)
        rows[0]['scene_sha256'] = 'other'
        with self.assertRaises(ValueError):
            comparison(rows)

    def test_runner_stops_on_changed_input_and_retains_all_rows(self):
        proof = self.folder / 'proof'
        proof.write_text('original')
        frozen = dict(inputs={str(proof): batch.sha(proof)}, checkpoint='matched', base_seed=42, cases=self.rows)

        def execute(args, case, out, manifest):
            proof.write_text('changed')
            return dict(case, status='PASS', action='PASS')

        out = self.folder / 'runs'
        with redirect_stdout(io.StringIO()):
            self.assertEqual(batch.run(None, frozen, out, execute=execute, summarize=comparison), 1)
        result = batch.read(out / 'summary.json')
        self.assertIn('changed', result['error'])
        self.assertEqual(result['not_run_episodes'], 29)
        self.assertEqual(sum(m['planned'] for m in result['by_mode'].values()), 30)
        self.assertNotIn('learned_seeded_batch_passed', result)

    @patch('calibrate_poses.subprocess.run')
    def test_native_offsets_require_all_views(self, run):
        scene = self.folder / 'scene.xml'
        scene.write_text('<mujoco><include file="panda.xml"/></mujoco>')
        suite = dict(cases=dict(left=dict(scene=str(scene))), poses='views')
        out = self.folder / 'bias.json'
        run.return_value.stdout = 'assess' + ' 0'*7 + '\n'
        with self.assertRaises(ValueError):
            calibrate(suite, 'native', out, str)
        self.assertFalse(out.exists())
        run.return_value.stdout += 'inspect_left' + ' 0'*7 + '\ninspect_right' + ' 0'*7
        calibrate(suite, 'native', out, str)
        self.assertEqual(len(batch.read(out)['offsets']), 3)


if __name__ == '__main__':
    unittest.main()
