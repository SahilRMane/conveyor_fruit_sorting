"""Camera-only planar interception and one bounded pre-contact reacquisition."""
import math


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def intercept(target, feedforward, hand, velocity, vertical, speed_limit, slack_s,
              x_bounds, y_limit):
    """Solve a move-blocked least squares problem, re-solved every Servo tick.

    The previous hand velocity persists for 40 ms. Fit a single planar velocity
    over the next 240 ms, penalizing deviation from target velocity. The Hessian
    is isotropic, so radial projection solves the speed-constrained problem.
    """
    if velocity is None:
        velocity = (0., 0., 0.)
    for vector in (target, feedforward, hand, velocity):
        require(len(vector) == 3 and all(map(math.isfinite, vector)), 'Invalid Cartesian state')
    require(all(map(math.isfinite, (speed_limit, vertical, slack_s, *x_bounds, y_limit)))
            and 0 < speed_limit and abs(vertical) <= speed_limit and slack_s > .28,
            'Invalid speed or insufficient prediction time')
    delay = .04
    times = (.04, .08, .12, .16, .20, .24)
    for t in (0., delay + times[-1]):
        require(x_bounds[0] <= target[0] + t * feedforward[0] <= x_bounds[1]
                and abs(target[1] + t * feedforward[1]) <= y_limit,
                'Predicted handle outside interception corridor')
    penalty = .025
    denominator = penalty + sum(t*t for t in times)
    planar = []
    for i in range(2):
        error = target[i] - hand[i] + delay * (feedforward[i] - velocity[i])
        planar.append(feedforward[i] + sum(times) * error / denominator)
    radius = math.sqrt(max(0., speed_limit**2 - vertical**2))
    norm = math.hypot(*planar)
    require(math.isfinite(norm), 'Nonfinite prediction')
    scale = radius / norm if norm > radius else 1.
    return (planar[0]*scale, planar[1]*scale, vertical)


class Reacquisition:
    """One zero-twist pause for aging but still valid pregrasp feedback."""
    limit_ns = 160_000_000

    def __init__(self):
        self.events = []
        self.pending = False
        self.last = (0, 0, 0)
        self.paused_ns = 0

    def brake(self, now, wall, capture, deadline):
        require(all(type(v) is int and v > 0 for v in (now, wall, capture, deadline))
                and all(a >= b for a, b in zip((now, wall, capture), self.last))
                and 0 <= now - capture < 150_000_000 and now < deadline,
                'Invalid recovery clocks or camera feedback')
        self.last = now, wall, capture
        age = now - capture
        if not self.pending:
            if age < 90_000_000:
                return False
            require(not self.events and deadline - now > self.limit_ns,
                    'No remaining recovery attempt or time')
            self.pending = True
            self.events.append(dict(start_ns=now, start_wall_ns=wall, capture_ns=capture,
                                    status='BRAKING'))
        event = self.events[0]
        elapsed = now - event['start_ns']
        wall_elapsed = wall - event['start_wall_ns']
        require(max(elapsed, wall_elapsed) < self.limit_ns, 'Reacquisition timeout')
        if capture > event['capture_ns'] and age < 60_000_000:
            self.pending = False
            self.paused_ns = elapsed
            event.update(status='RESUMED', resume_capture_ns=capture, elapsed_ns=elapsed,
                         elapsed_wall_ns=wall_elapsed)
        return self.pending
