#!/usr/bin/env python3
"""Node-free delay and missed-frame demonstration, without physical scoring."""
from collections import deque
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src/sorting_supervisor/scripts'))
from predictive_control import intercept, Reacquisition
from conditions import MODES


def trial(mode, missed):
    # 50 Hz commands, 25 Hz capture, 40 ms delivery and 40 ms command delay.
    pending = deque([0., 0.])
    speed, hand, velocity = .001, .55, 0.
    recovery = Reacquisition()
    errors = []
    brakes = 0
    for tick in range(100):
        now = 1_000_000_000 + tick * 20_000_000
        frame = tick // 2
        if not (missed and frame == 25):
            capture = 960_000_000 + frame * 40_000_000
            observed = .532 + speed * ((capture - 1_000_000_000) / 1e9)
        target = observed + speed * ((now - capture) / 1e9)
        error = target - hand
        errors.append(error)
        if mode == 'recovery' and recovery.brake(now, now, capture, 5_000_000_000):
            command = 0.
            brakes += 1
        elif mode == 'baseline':
            command = max(-.049, min(.049, speed + 4.*error))
        else:
            command = intercept((target, 0., .62), (speed, 0., 0.), (hand, 0., .62),
                                (velocity, 0., 0.), 0., .049, (5_000_000_000-now)/1e9,
                                (.48, .75), .02)[0]
        pending.append(command)
        velocity = pending.popleft()
        hand += .02 * velocity
    return dict(mode=mode, missed_frame=missed, brakes=brakes,
                recoveries=recovery.events, rms_mm=1000*math.sqrt(sum(e*e for e in errors)/len(errors)),
                final_error_mm=1000*abs(errors[-1]))


if __name__ == '__main__':
    print(json.dumps(dict(scope='1D delayed integrator only', physical_grasp='NOT_RUN',
                          trials=[trial(m, lost) for lost in (False, True) for m in MODES]), indent=2))
