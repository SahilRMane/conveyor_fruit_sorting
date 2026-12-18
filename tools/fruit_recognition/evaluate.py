"""Offline fruit-type proposals. No ROS command paths."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from torchvision.models import mobilenet_v3_small

from assets import GRAPE, CONFIRM, REVISION, SPLITS, WEIGHTS, sha

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'/p/'scripts') for p in ('sorting_perception', 'sorting_supervisor')]
from classifier_core import fit_temperature, metrics, softmax, require
from m4b_core import SingleViewPolicy

BACKBONE = '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'
CONFIG = dict(class_ids=['apple', 'banana'], bins={'apple':'bin_a', 'banana':'bin_b'},
              acceptance_confidence=.8, maximum_capture_age_s=.15, inspection_view='inspect_left')


def audit(root):
    data = json.loads((root/'manifest.json').read_text())
    require(data['revision'] == REVISION and data['backbone_sha256'] == sha(root/WEIGHTS) == BACKBONE,
            'Dataset or backbone changed')
    splits = GRAPE if data.get('grape') else CONFIRM if data.get('confirm') else SPLITS
    seen, groups, scenes = set(), {}, {}
    for r in data['rows']:
        split, group = r['split'], r['group']
        path = Path(r['path'])
        require(group in splits[split] and path.parent == Path('Training')/group
                and groups.setdefault(group, split) == scenes.setdefault(r['scene'], split) == split,
                'Split leakage')
        require(sha(root/path) == r['sha256'] and r['sha256'] not in seen, 'Changed or duplicate image')
        seen.add(r['sha256'])
    require(set(groups) == set(sum(splits.values(), ())) and
            all(sum(r['group']==g for r in data['rows']) == 16 for g in groups), 'Incomplete data')
    for i, row in enumerate(data['rows']):
        require(row['scene'] == data['rows'][i ^ 1]['scene']
                and row['group'] == data['rows'][i ^ 1]['group'], 'View association mismatch')
    return data['rows'], splits


class Encoder:
    def __init__(self, path):
        require(sha(path) == BACKBONE, 'Wrong MobileNet checkpoint')
        self.net = mobilenet_v3_small()
        self.net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        self.net.classifier = torch.nn.Identity()
        self.net.eval()

    @torch.inference_mode()
    def __call__(self, rgb):
        require(rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3, 'Expected RGB8')
        x = cv2.resize(rgb, (224, 224)).astype(np.float32)/255
        x -= [.485, .456, .406]
        x /= [.229, .224, .225]
        vector = self.net(torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0))[0].numpy()
        norm = np.linalg.norm(vector)
        require(np.isfinite(norm) and norm > 0, 'Invalid embedding')
        return vector/norm


def fit(train, labels, calibration, truth, margin=False):
    centers = np.stack([train[labels == k].mean(0) for k in range(2)])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    scores = calibration @ centers.T
    known = truth >= 0
    temperature = fit_temperature(scores[known], truth[known], (.005, 2.))
    probabilities = softmax(scores, temperature)
    def score(t):
        accepted = (scores.max(1) >= t) & (probabilities.max(1) >= .8)
        return (np.mean((accepted & (scores.argmax(1) == truth))[known])
                + np.mean(~accepted[~known]), t)
    threshold = max(np.linspace(0, 1, 201), key=score)
    if margin:
        # Absolute similarity shifts between varieties. Calibrate separation
        # on known and unknown examples, placing the cutoff inside the gap.
        gaps = np.abs(scores[:, 0]-scores[:, 1])
        low = np.quantile(gaps[~known], .95)
        high = np.quantile(gaps[known], .05)
        threshold = (low+high)/2
    return dict(centers=centers, temperature=temperature, threshold=threshold, margin=margin)


def classify(features, model):
    scores = features @ model['centers'].T
    p = softmax(scores, model['temperature'])
    evidence = np.abs(scores[:, 0]-scores[:, 1]) if model['margin'] else scores.max(1)
    return p, (evidence >= model['threshold']) & (p.max(1) >= .8)


def inspect(observations, config=CONFIG):
    policy = SingleViewPolicy(1, 0, config)
    for i, (p, accepted) in enumerate(observations):
        stamp = (i+1)*1_000_000_000
        if i:
            policy.start_inspection(stamp-100_000_000)
        decision = policy.observe(episode=1, pose='inspect_left' if i else 'assess',
                                  capture_ns=stamp, now_ns=stamp+20_000_000,
                                  probabilities=p if accepted else [.5, .5])
        if decision['action'] != 'INSPECT':
            return decision, policy.inspections
    raise ValueError('Missing follow-up image')


def run(root, out):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows, splits = audit(root)
    config = (dict(CONFIG, class_ids=['apple', 'grape'], bins={'apple':'bin_a', 'grape':'bin_b'})
              if splits is GRAPE else CONFIG)
    out.mkdir(parents=True, exist_ok=False)
    encoder = Encoder(root/WEIGHTS)

    def inputs(split):
        images, labels = [], []
        for r in rows:
            if r['split'] == split:
                rgb = cv2.imread(str(root/r['path']))[:, :, ::-1].copy()
                images.append(rgb)
                label = r['group'].split()[0].lower()
                labels.append(config['class_ids'].index(label) if label in config['class_ids'] else -1)
        return images, np.array(labels)

    def features(split):
        images, labels = inputs(split)
        return np.stack([encoder(im) for im in images]), labels

    model = fit(*features('train'), *features('calibration'), margin=splits in (CONFIRM, GRAPE))
    path = out/'calibration.npz'
    np.savez(path, **model)
    identity = dict(model_sha256=sha(path), backbone=BACKBONE, dataset=sha(root/'manifest.json'),
                    source=sha(Path(__file__)), classes=config['class_ids'], splits=splits)
    (out/'freeze.json').write_text(json.dumps(identity, indent=2))
    with np.load(path, allow_pickle=False) as archive:
        model = dict(archive)
    images, labels = inputs('test')
    known = labels >= 0
    elapsed, results, predictions = [], {}, {}
    for cover in (0, 35, 65):
        features_test = []
        for im in images:
            crop = im.copy()
            crop[:, :cover] = 110
            start = time.perf_counter_ns()
            v = encoder(crop)
            classify(v[None], model)
            elapsed.append((time.perf_counter_ns()-start)/1e6)
            features_test.append(v)
        p, accept = classify(np.stack(features_test), model)
        predictions[cover] = list(zip(p, accept))
        accepted = accept & known
        results[cover] = dict(known=metrics(p[known], labels[known], 10),
                              coverage=float(accept[known].mean()),
                              wrong_accepted=int((accepted & (p.argmax(1) != labels)).sum()),
                              accepted=int(accepted.sum()), unknown_rejection=float((~accept[~known]).mean()))
    # Adjacent views in the same source group are paired, never across splits.
    decisions = []
    for i, y in enumerate(labels):
        decision, count = inspect([predictions[65][i], predictions[0][i ^ 1]], config)
        decisions.append(dict(index=i, inspections=count, truth=int(y), **decision))
    (out/'proposals.json').write_text(json.dumps(decisions, indent=2))
    require(identity['model_sha256'] == sha(path), 'Calibration changed during evaluation')
    clean = results[0]
    latency = float(np.percentile(elapsed, 95))
    passed = (clean['known']['accuracy'] >= .9 and clean['coverage'] >= .75
              and clean['wrong_accepted'] <= .05*clean['accepted'] and clean['known']['ece'] <= .10
              and clean['unknown_rejection'] >= .8 and latency < 20)
    report = dict(status='PASS' if passed else 'FAIL', scope='offline RGB proposals only',
                  inference_p95_ms=latency, by_occlusion_percent=results,
                  inspected=sum(d['inspections'] for d in decisions),
                  correct_proposals=sum(d.get('class_id') == config['class_ids'][d['truth']]
                                        for d in decisions if d['truth'] >= 0),
                  unknown_passes=sum(d['action']=='PASS' for d in decisions if d['truth'] == -1),
                  freeze_sha256=sha(out/'freeze.json'))
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report['status'], 'CPU p95 ms', latency)
    return int(not passed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    raise SystemExit(run(args.root, args.out))
