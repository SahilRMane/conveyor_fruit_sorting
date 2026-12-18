"""Frozen 1D engineering stress tests. No robot, image pipeline or physical scoring."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import demo
import conditions
import predictive_control

NS = 1_000_000_000


def plan():
    rows = []
    # Arrival x, speed, Gaussian measurement std, delivery ms, lost frames, budget.
    for i, params in enumerate([
        (.530, .001, 0., 40, 0, 4.),
        (.540, .002, .0002, 50, 0, 4.),
        (.548, .003, .0004, 60, 1, 4.),
        (.552, .004, .0006, 70, 2, 4.),
        (.555, .005, .0008, 80, 3, 4.),
        (.556, .006, .0010, 60, 0, 1.4),
    ]):
        for seed in range(83021, 83026):
            rows.append(dict(level=i, seed=seed, **dict(zip(
                ('arrival', 'speed', 'noise', 'delay_ms', 'lost', 'budget'), params, strict=True))))
    return dict(cases=rows, modes=demo.MODES, scope='engineering stress only',
                source={Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                        for p in (__file__, demo.__file__, predictive_control.__file__, conditions.__file__)})


def trial(case, mode):
    rng = random.Random(case['seed'])
    errors = []
    hand, velocity, pending = .55, 0., [0., 0.]
    recovery = predictive_control.Reacquisition()
    deadline = NS + round(case['budget']*NS)
    reason = None
    for tick in range(100):
        now = NS + tick*20_000_000
        frame = tick//2
        if tick % 2 == 0 and not 25 <= frame < 25+case['lost']:
            capture = now-case['delay_ms']*1_000_000
            observed = case['arrival']+case['speed']*(capture-NS)/NS+rng.gauss(0, case['noise'])
        age = now-capture
        if age >= 150_000_000 or deadline-now <= 280_000_000:
            reason = 'stale' if age >= 150_000_000 else 'deadline'
            break
        speed = case['speed']
        target = observed + speed*age/NS
        try:
            if mode == 'recovery' and recovery.brake(now, now, capture, deadline):
                command = 0.
            elif mode == 'baseline':
                command = max(-.049, min(.049, speed+4.*(target-hand)))
            else:
                command = predictive_control.intercept((target,0.,.62), (speed,0.,0.),
                    (hand,0.,.62), (velocity,0.,0.), 0., .049, (deadline-now)/NS, (.48,.75), .02)[0]
        except ValueError as exc:
            reason = str(exc)
            break
        # True position is used only for scoring.
        errors.append((case['arrival']+speed*(now-NS)/NS-hand)*1000)
        pending.append(command)
        velocity = pending.pop(0)
        hand += .02*velocity
    return dict(mode=mode, **case, status='STOP' if reason else 'FINISHED', reason=reason,
                samples=len(errors), rms_mm=math.sqrt(sum(x*x for x in errors)/len(errors)) if errors else None,
                events=recovery.events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze','run'])
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    file = args.folder/'plan.json'
    design = plan()
    encoded = json.dumps(design, sort_keys=True, indent=2).encode()
    if args.stage == 'freeze':
        args.folder.mkdir(parents=True)
        file.write_bytes(encoded)
        return
    if file.read_bytes() != encoded:
        raise ValueError('Frozen stress design changed')
    rows = [trial(c,m) for c in design['cases'] for m in design['modes']]
    with (args.folder/'report.json').open('x') as out:
        json.dump(dict(plan_sha256=hashlib.sha256(encoded).hexdigest(), physical='NOT_RUN',
                       rows=rows), out, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
