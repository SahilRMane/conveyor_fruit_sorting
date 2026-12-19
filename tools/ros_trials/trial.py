"""Launch isolated live trials outside the frozen comparison schedule."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import uuid

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path[:0] = [str(TOOLS / name) for name in ('control_comparison','M5F-seeded-selector')]
from benchmark import freeze
import run_seeded_m5 as batch

require = batch.require


def launch(args, case, folder, experiment, launch_file, episode_file):
    folder.mkdir()
    case_file = folder/'case.json'
    batch.write_json(case_file, case)
    token = uuid.uuid4().hex
    env = dict(os.environ, SORTING_M4_BATCH_TOKEN=token, ROS_LOG_DIR=str(folder/'ros-logs'))
    processes = []
    try:
        batch.wait_empty_graph()
        with (folder/'launch.log').open('w') as log, (folder/'episode.log').open('w') as trace:
            def start(command, output):
                p = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT,
                                     start_new_session=True)
                processes.append(p)
                return p
            graph = start(['ros2','launch',str(launch_file),f'suite_dir:={args.suite_dir}',
                           f'case_file:={case_file}','headless:=true'],log)
            batch.wait_settled_clock(env,log)
            episode = start([sys.executable,str(episode_file),'--suite-dir',str(args.suite_dir),
                             '--case-file',str(case_file),'--output-dir',str(folder/'result')],trace)
            status = episode.wait(timeout=480)
            require(graph.poll() is None, 'Launch exited')
    finally:
        teardown = batch.cleanup(processes[::-1],token)
        batch.write_json(folder/'teardown.json',teardown)
    require(not teardown['forced_termination'],'Forced termination')
    path = folder/'result/summary.json'
    report = batch.read(path)
    require(status == 0 and report['status']=='PASS', report.get('error','Episode failed'))
    require(report['final_owner']=='HOLD' and report['overlap_violations']==0 and
            report['final_reset_status']=='PASS' and report['final_hold_status']=='PASS',
            'Incomplete terminal proof')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--root',type=Path,default=Path('results/selector-02'))
    parser.add_argument('--m4-batch-dir',type=Path,default=Path('results/validation-04/m4'))
    parser.add_argument('--color',choices=['red','green'],default='red')
    args = parser.parse_args()
    root = args.root.resolve()
    args.m4_batch_dir = args.m4_batch_dir.resolve()
    args.suite_dir = root/'suite'
    args.left_report = root/'left/summary.json'
    args.right_report = root/'right/summary.json'
    args.m5f_dir = root/'m5f-04'
    args.profile = 'inbound'
    args.headless = True
    args.plan_dir = args.out.resolve()
    args.plan_dir.mkdir(parents=True)
    frozen = freeze(args,True)
    case, = [c for c in frozen['cases'] if c['control_mode']=='recovery'
             and c['fixture']==args.color+'_clear']
    folder = args.plan_dir/'exercise'
    episode = HERE/'recovery.py'
    frozen['inputs'].update({str(p):batch.sha(p) for p in (HERE/'trial.py',episode)})
    batch.write_json(args.plan_dir/'inputs.json',frozen)
    report = launch(args,case,folder,'recovery',TOOLS/'control_comparison/held_out.launch.py',episode)
    require(all(batch.sha(path)==sha for path,sha in frozen['inputs'].items()),'Changed inputs')
    require(not batch.check_episode(report,case,frozen,checkpoint='matched-episode'),'Missed sort')
    from recovery import verify
    proof = verify(report)
    proof.update(report_sha256=batch.sha(folder/'result/summary.json'),
                 inputs_sha256=batch.sha(args.plan_dir/'inputs.json'))
    batch.write_json(args.plan_dir/'verified.json',proof)
    print(proof)


if __name__ == '__main__':
    main()
