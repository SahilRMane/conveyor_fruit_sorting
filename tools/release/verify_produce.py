"""Recompute wrist decisions from ROS camera frames and audit all nine outcomes."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ros_trials'))
from produce import LABELS, WristModel, digest
from sort import verify
from trial import require, batch


def audit(root, destination):
    summary = batch.read(root/'verified.json')
    require(summary['status']=='PASS' and [r['label'] for r in summary['cases']]==LABELS,
            'Incomplete or reordered cases')
    hashes = set()
    frames = {}
    for row in summary['cases']:
        label = row['label']
        folder = root/label/'trial'
        path = folder/'result/summary.json'
        require(digest(path)==row['report_sha256'] and digest(folder/'case.json')==row['case_sha256'],
                f'{label} evidence changed')
        report = batch.read(path)
        case = batch.read(folder/'case.json')
        require(case['expected_class']==label and case['seed']==summary['seed']
                and verify(case,report).items() <= row.items(), f'{label} summary mismatch')
        teardown = batch.read(folder/'teardown.json')
        require(teardown['status']=='PASS' and not teardown['forced_termination']
                and row['owner']=='HOLD' and row['reset']=='PASS' and row['overlaps']==0
                and row['max_slip_mm']<3 and row['max_delivery_ms']<=50
                and report['physical']['final_state']['contact_schema_version']==3
                and report['controller']['class_decision']['class_id']==label
                and sum(row['floor_N'])-max(row['floor_N'])<.1, f'{label} physical check failed')
        sample, = report['inspection']['samples']
        frame = folder/'result'/f"assess-{sample['capture_ns']}.png"
        rgb = cv2.cvtColor(cv2.imread(str(frame)),cv2.COLOR_BGR2RGB)
        x0,y0,x1,y1 = sample['crop_xyxy']
        model = WristModel(case['weights'])
        hashes.add(model.sha)
        prediction = model.infer(rgb[y0:y1,x0:x1])
        np.testing.assert_allclose(prediction['probabilities'],report['inspection']['decision']['probabilities'],
                                   rtol=1e-6,atol=1e-8)
        require(LABELS[int(np.argmax(prediction['probabilities']))]==label and
                row['model_sha256']==model.sha, f'{label} RGB replay differs')
        row['frame_sha256'] = digest(frame)
        row['crop_xyxy'] = sample['crop_xyxy']
        frames[label] = frame
    require(len(hashes)==1,'Models changed between trials')
    destination.mkdir(parents=True)
    for label,frame in frames.items():
        shutil.copyfile(frame,destination/(label+'.png'))
    (destination/'verified.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(f'Verified {len(frames)} placements and replayed all wrist decisions')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('destination',type=Path)
    args = parser.parse_args()
    audit(args.root,args.destination)
