"""Generate and run one or all nine live wrist RGB trials in the ROS overlay."""
import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from ament_index_python.packages import get_package_prefix

from trial import launch, require, batch, HERE, TOOLS
from produce import generate, LABELS, WristModel, digest, BINS


def prepare(args, label, index):
    suite = batch.read(args.suite_dir/'suite.json')
    folder = Path(suite['preflight'])/'inspection'
    source = Path(batch.read(folder/'preflight.json')['scene_paths']['red_clear:late'])
    root = args.out/label
    scene = generate(source,args.scans,root,label,args.seed)
    base = mj.MjModel.from_xml_path(str(source))
    station = mj.MjModel.from_xml_path(str(scene))
    for key in ('key_qpos','key_ctrl','jnt_range','actuator_ctrlrange'):
        np.testing.assert_array_equal(getattr(base,key),getattr(station,key))
    for key in ('mass','inertia'):
        np.testing.assert_allclose(getattr(base.body('tray'),key),getattr(station.body('tray'),key))
    visual = station.geom('fruit_visual_body')
    require(not visual.contype and not visual.conaffinity and station.ngeom>base.ngeom,
            'Invalid scan or station geometry')
    for name,x,y in BINS.values():
        np.testing.assert_allclose(station.body('bin_'+name).pos,[x,y,0.])
    require(station.key('home').qpos[9]==.73 and station.opt.timestep==.002,'Unexpected station start')
    model = WristModel(args.weights)
    meta = batch.read(args.weights.parent/'model.json')
    require(args.seed not in meta['seeds'] and model.sha==meta['sha256'] and meta['labels']==LABELS,
            'Model or evaluation seed mismatch')
    paths = [*root.glob('*.xml'),root/'skin.png',args.weights,args.weights.parent/'model.json',
             args.scans/label.split('_')[0]/'fruit.obj',source,source.parent/'panda.xml',
             args.suite_dir/'suite.json',folder/'camera_plugins.yaml',folder/'cameras.yaml',folder/'filter.yaml',
             *HERE.glob('*.py'),TOOLS/'live_produce/fixture.py',TOOLS/'control_comparison/inbound.py',
             TOOLS/'M5B-moving-views/probe_m5b.py',TOOLS/'M5E-learned-sorting/run_m5e.py',
             TOOLS/'M5F-seeded-selector/run_episode.py',TOOLS/'M5D-live-selector/probe_m5d.py']
    for package in ('sorting_control','sorting_simulation','sorting_perception','sorting_supervisor'):
        prefix = Path(get_package_prefix(package))
        paths.extend((prefix/'lib'/package).glob('*.py'))
        paths.extend((prefix/'lib').glob('libsorting*.so'))
        paths.extend((prefix/'share'/package/'config').glob('*.yaml'))
    require(any(p.name=='produce_config.py' for p in paths),'Source the produce overlay')
    for package, files in [('sorting_control',['arm_command_gate','camera_sort_scene','produce_config','sort_core']),
                           ('sorting_perception',['m3d_evaluator'])]:
        for stem in files:
            installed = Path(get_package_prefix(package))/'lib'/package/(stem+'.py')
            source_file = TOOLS.parent/'src'/package/'scripts'/(stem+'.py')
            require(digest(installed)==digest(source_file),'Rebuild the produce overlay before running')
    case = dict(scene=str(scene),inspection_dir=str(folder),weights=str(args.weights),
                expected_class=label,index=index,seed=args.seed,viewer=args.viewer,inputs={str(p):digest(p) for p in paths})
    batch.write_json(root/'station.json',case)
    return case


def verify(case, report):
    require(all(digest(p)==sha for p,sha in case['inputs'].items()),'Changed inputs')
    decision = report['inspection']['decision']
    expected = case['expected_class']
    target = 'bin_'+BINS[expected.split('_')[1]][0]
    state = report['physical']['final_state']
    require(report['acceptance_passed'] and report['camera_only'] and
            report['physical_grasp']==report['placement_status']=='PASS'
            and all(report[key]['status']=='PASS' for key in
                    ('inspection_isolation','pickup_isolation','physical','reset','timing',
                     'wrist_timing','continuous_transport','inbound'))
            and decision['class_id']==expected and decision['proposed_bin']==target
            and decision['model_sha256']==digest(case['weights']) and decision['confidence']>=.8
            and report['physical']['selected_bin']==target and state['bin_names']==['bin_a','bin_b','bin_c']
            and state['bin_floor_force_N'][state['bin_names'].index(target)]>4.5,
            'Missing verified condition, pickup or destination proof')
    return dict(status='PASS',label=expected,decision=decision['class_id'],bin=target,
                score=decision['confidence'],travel_m=report['inbound']['travel_m'],
                floor_N=state['bin_floor_force_N'],final_xyz=state['tray_xyz'],
                settled_samples=report['physical']['placement_samples'],
                max_slip_mm=1000*report['physical']['maximum_hand_frame_slip_m'],
                max_delivery_ms=1000*report['timing']['maximum_delivery_age_s'],
                wrist_age_ms=1000*report['inspection']['samples'][0]['age_sim_s'],
                scene_sha256=report['scene_sha256'],
                reset=report['final_reset_status'],owner=report['final_owner'],
                overlaps=report['overlap_violations'],model_sha256=report['model_sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--suite-dir',type=Path,default=Path('results/selector-02/suite'))
    parser.add_argument('--weights',type=Path,default=Path('results/wrist01/weights.npz'))
    parser.add_argument('--scans',type=Path,default=Path('results/produce/view02'))
    parser.add_argument('--seed',type=int,default=129)
    parser.add_argument('--label',choices=LABELS)
    parser.add_argument('--viewer',action='store_true',help='Show the live MuJoCo window')
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    for key in ('out','suite_dir','scans','weights'):
        setattr(args,key,getattr(args,key).resolve())
    require(1<=int(os.environ.get('ROS_DOMAIN_ID','0'))<=232,'Set a private ROS domain')
    args.out.mkdir(parents=True)
    labels = [args.label] if args.label else LABELS
    cases = [prepare(args,label,i) for i,label in enumerate(labels,1)]
    if args.prepare_only:
        return
    results = []
    for case in cases:
        folder = Path(case['scene']).parent/'trial'
        print('Running',case['index'],case['expected_class'],flush=True)
        report = launch(args,case,folder,'produce',HERE/'station.launch.py',HERE/'episode.py')
        row = verify(case,report)
        row.update(report_sha256=digest(folder/'result/summary.json'),case_sha256=digest(folder/'case.json'))
        results.append(row)
        batch.write_json(folder/'verified.json',row)
        print(row,flush=True)
    batch.write_json(args.out/'verified.json',dict(status='PASS',seed=args.seed,cases=results))


if __name__=='__main__':
    main()
