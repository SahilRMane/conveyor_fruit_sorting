#!/usr/bin/env python3
"""Regenerate the M4B through M5F prerequisites in a new results directory."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'M4D-seeded-batch-v2'))
from run_seeded_m4 import cleanup, wait_empty_graph, wait_settled_clock


def pilot(launch, command, log):
    wait_empty_graph()
    token = uuid.uuid4().hex
    env = dict(os.environ, SORTING_M4_BATCH_TOKEN=token)
    sim = test = None
    try:
        with log.open('x') as stream:
            sim = subprocess.Popen(launch, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
            wait_settled_clock(env, stream)
            # Allow the visible pilot graph to finish discovery before auditing subscribers.
            time.sleep(3.)
            test = subprocess.Popen(command, env=env, start_new_session=True)
            end = time.monotonic() + 500
            while test.poll() is None:
                if sim.poll() is not None or time.monotonic() >= end:
                    raise RuntimeError(f'Simulator exited or pilot timed out. See {log}')
                time.sleep(.2)
            if test.returncode:
                raise subprocess.CalledProcessError(test.returncode, command)
    finally:
        cleanup([test, sim], token)


def rebuild(root, dry, resume_moving=False, resume_physical=False, resume_handoff=False, selector_output=None):
    if not dry:
        if not (os.environ.get('DISPLAY') and os.environ.get('SORTING_RENDER_BACKEND') == 'nvidia'
                and 1 <= int(os.environ.get('ROS_DOMAIN_ID', 0)) <= 232):
            raise RuntimeError('Use a visible NVIDIA desktop and a dedicated ROS domain')
        if resume_moving or resume_physical or resume_handoff or selector_output:
            from ament_index_python.packages import get_package_prefix
            sys.path.insert(0, str(Path(get_package_prefix('sorting_supervisor'))/'lib/sorting_supervisor'))
            from m4c_common import checked_preflight
            checked_preflight(root/'moving')
            if resume_physical or selector_output:
                from m4d_common import checked_preflight as check_physical
                _, physical = check_physical(root/'physical')
        else:
            root.mkdir(parents=True)
    b, c, d, gate, m4, a, model, suite = [root / n for n in
        ('stationary', 'moving', 'physical', 'gate.json', 'm4', 'm5a', 'm5c', 'suite')]
    if resume_moving and gate.exists():
        gate = root / ('gate-'+uuid.uuid4().hex[:8]+'.json')
    if resume_handoff:
        gate = max(root.glob('gate*.json'), key=lambda p:p.stat().st_mtime_ns)
    number = 0

    def step(*args, launch=None):
        nonlocal number
        number += 1
        if (selector_output and number < 27) or (resume_handoff and number < 17) or (resume_moving and number < 9) or (resume_physical and number < 20):
            return
        command = list(map(str, args))
        if launch:
            print(f'[{number} viewer]', shlex.join(launch), flush=True)
        print(f'[{number}]', shlex.join(command), flush=True)
        if dry:
            return
        if launch:
            suffix = '-'+uuid.uuid4().hex[:8] if resume_physical else ''
            if (resume_handoff and number in (17, 18)) or (resume_moving and 9 <= number <= 15):
                reports = sorted(root.glob(Path(command[-1]).name+'*/summary.json'), key=lambda p:p.stat().st_mtime_ns)
                if reports and json.loads(reports[-1].read_text()).get('status') == 'PASS':
                    if resume_handoff:
                        return
                    timing = reports[-1].with_name('timing-diagnosis.json')
                    if timing.exists() and json.loads(timing.read_text())['timing_diagnostic']['observed']['status']=='PASS':
                        return  # The subsequent aggregate revalidates every report.
                suffix = '-' + uuid.uuid4().hex[:8]
                command[-1] += suffix
            pilot(launch, command, root / f'launch-{number:02d}{suffix}.log')
        else:
            subprocess.run(command, check=True, timeout=7200)

    def viewer(stage, folder, fixture, arrival='upstream'):
        cmd = ['ros2', 'launch', 'sorting_supervisor', f'panda_m4{stage}.launch.py',
               f'preflight_dir:={folder}', f'fixture:={fixture}', 'headless:=false']
        if stage != 'b':
            cmd.append(f'arrival:={arrival}')
        return cmd

    ros = ['ros2', 'run', 'sorting_supervisor']
    py = sys.executable
    colors = ('red', 'green')
    step(*ros, 'validate_m4b.py', '--output-dir', b)
    for color in colors:
        for cover in ('clear', 'partial', 'covered'):
            fixture = color + '_' + cover
            step(*ros, 'test_m4b.py', '--preflight-dir', b, '--expected-class', color+'_fruit',
                 '--expected-action', 'PASS' if cover == 'covered' else 'PICK_READY',
                 '--expected-inspections', int(cover != 'clear'), '--output-dir', root / ('M4B-'+fixture),
                 launch=viewer('b', b, fixture))
    step(*ros, 'validate_m4c.py', '--m4b-results-root', root, '--output-dir', c)
    sys.path.insert(0, str(TOOLS / 'M4D-handoff'))
    from verify_m4c_gate import CASES
    for (fixture, arrival), (label, route) in CASES.items():
        step(*ros, 'test_m4c.py', '--preflight-dir', c, '--expected-class', label,
             '--expected-path', route, '--output-dir', root / f'M4C-{fixture}-{arrival}',
             launch=viewer('c', c, fixture, arrival))
    step(py, TOOLS/'M4D-handoff/verify_m4c_gate.py', '--results-root', root, '--preflight-dir', c, '--output', gate)
    for color in colors:
        step(py, TOOLS/'M4D-handoff/probe_m4d_handoff.py', '--gate', gate, '--preflight-dir', c,
             '--expected-class', color+'_fruit', '--expected-path', 'inspect',
             '--output-dir', root / f'M4D1-{color}-handoff-live', launch=viewer('c', c, color+'_partial'))
    step(*ros, 'validate_m4d.py', '--results-root', root, '--output-dir', d)
    for color in colors:
        out = root / ('pilot-'+color)
        if resume_physical and not dry:
            pointer = root / f'M4D-partial-{color}-current.txt'
            if pointer.exists():
                from batch_core import check_prerequisite
                report = Path(pointer.read_text().strip())/'summary.json'
                latest = max(root.glob(f'pilot-{color}*/summary.json'),key=lambda p:p.stat().st_mtime_ns)
                if latest == report:
                    check_prerequisite(json.loads(report.read_text()),color,physical['installed_manifest'])
                    number += 1
                    continue
            out = root / ('pilot-'+color+'-'+uuid.uuid4().hex[:8])
        step(*ros, 'test_m4d.py', '--preflight-dir', d, '--expected-class', color+'_fruit',
             '--expected-path', 'inspect', '--output-dir', out, launch=viewer('d', d, color+'_partial'))
        if selector_output:
            continue
        pointer = root / f'M4D-partial-{color}-current.txt'
        if dry:
            print('printf "%s\\n"', shlex.quote(str(out)), '>', shlex.quote(str(pointer)))
        else:
            pointer.write_text(str(out)+'\n')
    step(py, TOOLS/'M4D-seeded-batch-v2/run_seeded_m4.py', '--preflight-dir', d,
         '--results-root', root, '--output-dir', m4)
    step(py, TOOLS/'M5A-calibration/evaluate_m5a.py', '--m4-batch-dir', m4, '--output-dir', a)
    probes = TOOLS/'M5B-moving-views'
    for color in colors:
        step(py, probes/'probe_m5b.py', '--m4-batch-dir', m4, '--m5a-dir', a,
             '--fixture', color+'_partial', '--output-dir', root / ('probe-'+color),
             launch=viewer('d', d, color+'_partial'))
    step(py, TOOLS/'M5C-view-utility/train_m5c.py', '--m4-batch-dir', m4, '--m5a-dir', a,
         '--red-probe-dir', root/'probe-red', '--green-probe-dir', root/'probe-green', '--output-dir', model)
    if selector_output:
        root = selector_output.resolve()
        if not dry:
            root.mkdir(parents=True)
        suite = root/'suite'
    live = TOOLS/'M5D-live-selector'
    step(py, live/'prepare_m5d.py', '--preflight-dir', d, '--m5c-dir', model,
         '--m5b-code', probes, '--calibrate-poses', '--output-dir', suite)
    for stage, names in [('proposal', ('left', 'right', 'late')), ('sort', ('left', 'right'))]:
        for name in names:
            launch = ['ros2', 'launch', str(live/'m5d.launch.py'), f'suite_dir:={suite}', f'case:={name}']
            args = ['--suite-dir', suite, '--case', name]
            if stage == 'proposal':
                step(py, live/'probe_m5d.py', *args, launch=launch)
            else:
                step(py, TOOLS/'M5E-learned-sorting/run_m5e.py', *args, '--output-dir', root/name, launch=launch)
    step(py, TOOLS/'M5F-seeded-selector/run_seeded_m5.py', '--suite-dir', suite, '--m4-batch-dir', m4,
         '--left-report', root/'left/summary.json', '--right-report', root/'right/summary.json',
         '--output-dir', root/'m5f')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--dry-run', action='store_true', help='Print commands without starting ROS or writing files')
    parser.add_argument('--resume-moving', action='store_true', help='Resume before the M4C aggregate with checked moving preflight')
    parser.add_argument('--resume-physical', action='store_true', help='Recheck both preflights and repeat outstanding physical pilots in new directories')
    parser.add_argument('--resume-handoff', action='store_true', help='Repeat failed handoffs against the checked aggregate')
    parser.add_argument('--selector-output', type=Path, help='Use checked M5C and write a fresh M5D–F suite in a new directory')
    args = parser.parse_args()
    rebuild(args.root.resolve(), args.dry_run, args.resume_moving, args.resume_physical, args.resume_handoff, args.selector_output)
