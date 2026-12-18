"""Offline fruit/condition recognition. Never publishes a pickup command."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

from prepare import FRUITS, STATES, HERE, digest
sys.path.insert(0,str(HERE.parent/'fruit_recognition'))
from evaluate import Encoder, WEIGHTS, fit_temperature, softmax, metrics

CLASSES = [(f,s) for f in FRUITS for s in STATES]


def audit(rows):
    if len(set(r['sha256'] for r in rows)) != len(rows):
        raise ValueError('Duplicate photo')
    for split,n in [('train',64), ('test',20)]:
        for fruit,state in CLASSES:
            if sum((r['split'],r['fruit'],r['state'])==(split,fruit,state) for r in rows)!=n:
                raise ValueError('Incomplete photo split')
    if len(rows)!=756:
        raise ValueError('Unexpected photo records')


def head(x,y):
    # Multi-output ridge in the dual, using normalized MobileNetV3 features.
    return x.T @ np.linalg.solve(x@x.T + .05*np.eye(len(x)),np.eye(9)[y])


def predict(scores,temperature):
    p=softmax(scores,temperature)
    result=[]
    for row in p:
        k=int(row.argmax())
        fruit,state=CLASSES[k]
        result.append(dict(fruit=fruit,condition=state,confidence=float(row[k]),
                           decision='PROPOSAL' if row[k]>=.8 else 'ABSTAIN'))
    return result


def run(root, weights, views, out):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows=json.loads((root/'photos.json').read_text())
    audit(rows)
    out.mkdir(parents=True)
    encoder=Encoder(weights/WEIGHTS)
    def features(split):
        x,y=[],[]
        for r in rows:
            if r['split']!=split:
                continue
            path=root/r['path']
            if digest(path.read_bytes())!=r['sha256']:
                raise ValueError('Photo changed')
            x.append(encoder(cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)))
            y.append(CLASSES.index((r['fruit'],r['state'])))
        return np.stack(x),np.array(y)
    train,labels=features('train')
    calibration=np.arange(len(train))%64>=48
    w=head(train[~calibration],labels[~calibration])
    t=fit_temperature(train[calibration]@w,labels[calibration],(.005,2.))
    path=out/'head.npz'
    np.savez(path,w=w,temperature=t,classes=CLASSES)
    identity=dict(model=digest(path.read_bytes()),software=digest(Path(__file__).read_bytes()),
                  photos=digest((root/'photos.json').read_bytes()),weights=digest((weights/WEIGHTS).read_bytes()))
    (out/'freeze.json').write_text(json.dumps(identity,indent=2))
    test,truth=features('test')
    scores=test@w
    p=softmax(scores,t)
    predicted=p.argmax(1)
    accepted=p.max(1)>=.8
    matrix=np.zeros((9,9),int)
    np.add.at(matrix,(truth,predicted),1)
    report=dict(scope='Offline photo split. Source instance identities unavailable.',
                classes=CLASSES,train=432,calibration=144,test=len(test),matrix=matrix.tolist(),
                fruit_correct=int(np.sum(truth//3==predicted//3)),
                condition_correct=int(np.sum(truth%3==predicted%3)),
                joint_correct=int(np.sum(truth==predicted)),ece=metrics(p,truth,10)['ece'],
                accepted=int(accepted.sum()),wrong_accepted=int(np.sum(accepted & (truth!=predicted))))
    observations=[]
    for fruit in FRUITS:
        for image in sorted((views/fruit).glob('view-*.png')):
            rgb=cv2.cvtColor(cv2.imread(str(image)),cv2.COLOR_BGR2RGB)
            # Fixed diagnostic camera centered on the tray fruit. No evaluator mask.
            start=time.perf_counter_ns()
            prediction,=predict(encoder(rgb[70:290,130:350])[None]@w,t)
            observations.append(dict(scene_fruit=fruit,view=image.name,**prediction,
                                inference_ms=(time.perf_counter_ns()-start)/1e6))
    if len(observations)!=9:
        raise ValueError('Expected three rendered views per fruit')
    report.update(rendered_views=observations,
                  rendered_type_correct=sum(r['scene_fruit']==r['fruit'] for r in observations),
                  rendered_condition_truth=None,physical_pickup_permitted=False)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print({k:v for k,v in report.items() if isinstance(v,(float,int))})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','weights','views','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
