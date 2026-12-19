#!/usr/bin/env python3
"""Freeze or execute a matched comparison against freshly revalidated M5F."""
import argparse
import os
from pathlib import Path
import sys

from conditions import comparison, design, variant
from inbound import inbound_cases, inbound_variant

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'M5F-seeded-selector'))


def freeze(args, prepare):
    import run_seeded_m5 as batch

    frozen = batch.manifest(args)
    inputs = frozen['inputs']
    baseline = args.m5f_dir / 'manifest.json'
    summary = args.m5f_dir / 'summary.json'
    prior = batch.read(baseline)
    prior.pop('ros_domain_id', None)
    proof = batch.read(summary)
    batch.require(prior == frozen and proof['manifest_sha256'] == batch.sha(baseline)
                  and proof['status'] == 'PASS' and proof['learned_seeded_batch_passed']
                  and len(proof['cases']) == len(frozen['cases']) == 11,
                  'A fresh complete M5F regression is required')
    for case, row in zip(frozen['cases'], proof['cases'], strict=True):
        report = row['report_path']
        batch.require(row['status'] == 'PASS' and row['teardown']['status'] == 'PASS'
                      and batch.sha(report) == row['report_sha256']
                      and not batch.check_episode(batch.read(report), case, frozen),
                      'M5F evidence differs')
        inputs[report] = row['report_sha256']
    suite = batch.read(args.suite_dir / 'suite.json')
    for path in [baseline, summary, Path(suite['preflight']) / 'preflight.json',
                 Path(suite['preflight']) / 'inspection/preflight.json',
                 *(args.suite_dir / name / 'summary.json' for name in ('left', 'right', 'late')),
                 *suite['cases']['right']['files'], suite['selector'], suite['poses'], suite['m5b_helper'],
                 *HERE.glob('*.py'), *(HERE.parent / 'M5D-live-selector').glob('*.py')]:
        inputs[str(path)] = batch.sha(path)
    held = args.profile == 'held-out'
    inbound = args.profile == 'inbound'
    cases = design(inbound_cases(frozen['cases']) if inbound else frozen['cases'], held)
    headless = getattr(args, 'headless', False)
    batch.require(not headless or held or inbound, 'Headless requires a derived scene')
    frozen['headless'] = headless
    if held or inbound:
        derive = inbound_variant if inbound else variant
        for case in cases:
            folder = args.plan_dir / case['condition_id']
            if prepare and not folder.exists():
                folder.mkdir()
                for path, data in derive(case, folder).items():
                    path.write_bytes(data)
            for path, data in derive(case, folder).items():
                batch.require(path.read_bytes() == data, 'Held-out input differs')
                inputs[str(path)] = batch.sha(path)
            scene = folder / Path(case['source_scene']).name
            case.update(scene=str(scene), scene_sha256=batch.sha(scene))
    frozen.update(checkpoint='matched-' + args.profile, cases=cases,
                  seed_scope='M5F fixtures, fixed mode order seed 61403, release-v1 cue seeds',
                  physics_seed_controlled=False, planner_seed_controlled=False,
                  ros_domain_id=int(os.environ.get('ROS_DOMAIN_ID', '0')),
                  environment={k: os.environ.get(k) for k in (
                      'ROS_DISTRO', 'RMW_IMPLEMENTATION', 'SORTING_RENDER_BACKEND', 'OPENBLAS_NUM_THREADS')})
    return frozen


def execute(args, case, out, frozen):
    import run_seeded_m5 as batch

    def launch(path):
        return [str(HERE / 'held_out.launch.py'), f'suite_dir:={args.suite_dir}', f'case_file:={path}',
                f"headless:={str(frozen['headless']).lower()}"]

    def evaluate(report, expected, manifest):
        batch.require(report['checkpoint'] == 'matched-episode'
                      and report['control_mode'] == expected['control_mode']
                      and report['condition_id'] == expected['condition_id']
                      and report['camera_only'] is True
                      and all(report[key]['status'] == 'PASS' for key in
                              ('inspection_isolation', 'pickup_isolation', 'reset')),
                      'Matched controller or isolation proof differs')
        missed = batch.check_episode(report, expected, manifest, checkpoint='matched-episode')
        return missed

    row = batch.run_case(args, case, out, frozen, evaluate=evaluate,
                         launch_for=launch if args.profile in ('held-out', 'inbound') else None)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('prepare', 'run'))
    parser.add_argument('--profile', required=True, choices=('development', 'held-out', 'inbound'))
    for name in ('suite-dir', 'm4-batch-dir', 'left-report', 'right-report', 'm5f-dir', 'plan-dir'):
        parser.add_argument('--' + name, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument('--headless', action='store_true', help='Disable only the desktop MuJoCo viewer')
    args = parser.parse_args()
    import run_seeded_m5 as batch
    batch.require(1 <= int(os.environ.get('ROS_DOMAIN_ID', '0')) <= 232, 'Set ROS_DOMAIN_ID')
    prepare = args.operation == 'prepare'
    plan = args.plan_dir / 'plan.json'
    if prepare:
        args.plan_dir.mkdir(parents=True)
    frozen = freeze(args, prepare)
    if prepare:
        batch.write_json(plan, frozen)
        print(f"Prepared {len(frozen['cases'])} episodes, no simulator started. Plan SHA256 {batch.sha(plan)}")
        return 0
    batch.require((args.headless or os.environ.get('DISPLAY')) and batch.read(plan) == frozen,
                  'Desktop missing or frozen plan differs')
    frozen['inputs'][str(plan)] = batch.sha(plan)
    return batch.run(args, frozen, args.plan_dir / 'runs', execute=execute, summarize=comparison)


if __name__ == '__main__':
    raise SystemExit(main())
