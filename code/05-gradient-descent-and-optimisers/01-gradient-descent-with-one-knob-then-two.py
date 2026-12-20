# Checks every number in 05-gradient-descent-and-optimisers/01-gradient-descent-with-one-knob-then-two.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def descend(slope, w, rate, steps):
    path = [w]
    for _ in range(steps):
        w = w - rate * slope(w)
        path.append(w)
    return path


def descend_many(gradient, weights, rate, steps):
    path = [tuple(weights)]
    for _ in range(steps):
        slopes = gradient(*weights)
        weights = [w - rate * g for w, g in zip(weights, slopes)]
        path.append(tuple(weights))
    return path


cost = lambda w: (w - 3) ** 2
slope = lambda w: 2 * (w - 3)
p = descend(slope, 0.0, 0.1, 30)
check("weights", [r(w, 4) for w in p[:6]],[0, 0.6, 1.08, 1.464, 1.7712, 2.017])
check("costs", [r(cost(w), 3) for w in p[:6]],[9, 5.76, 3.686, 2.359, 1.51, 0.966])
check("slopes", [r(slope(w), 3) for w in p[:6]],[-6, -4.8, -3.84, -3.072, -2.458, -1.966])
check("after 10, 20, 30", [[r(p[k], 3), r(cost(p[k]), 6)] for k in (10, 20, 30)],[2.678, 0.103763, 2.965, 0.001196, 2.996, 1.4e-05])
check("distance shrinks by 0.8", [r((3 - p[k + 1]) / (3 - p[k])) for k in range(4)],[0.8, 0.8, 0.8, 0.8])
check("from the other side", [r(w, 3) for w in descend(slope, 5.0, 0.1, 3)],[5, 4.6, 4.28, 4.024])
f2 = lambda a, b: (a - 3) ** 2 + 2 * (b + 1) ** 2
g2 = lambda a, b: (2 * (a - 3), 4 * (b + 1))
q = descend_many(g2, [0.0, 0.0], 0.1, 20)
check("two knobs", [[r(v) for v in pt] for pt in q[:4]],[0, 0, 0.6, -0.4, 1.08, -0.64, 1.464, -0.784])
check("two knobs, costs", [r(f2(*pt)) for pt in q[:4]],[11, 6.48, 3.946, 2.453])
check("two knobs, gradients", [[r(v) for v in g2(*pt)] for pt in q[:3]],[-6, 4, -4.8, 2.4, -3.84, 1.44])
check("two knobs, step 20", [r(v) for v in q[20]],[2.965, -1])
check("promised and real fall, step 1", [0.1 * 36, r(cost(0) - cost(0.6))],[3.6, 3.24])
check("promised and real fall, tiny rate", [0.001 * 36, r(cost(0) - cost(0.006), 4)],[0.036, 0.036])
check("check yourself", [5 - 0.1 * 4, r(descend(slope, 5.0, 0.1, 1)[1])],[4.6, 4.6])
check("lengths of the steps", [r(p[k + 1] - p[k], 2) for k in range(5)], [0.6, 0.48, 0.38, 0.31, 0.25])

finish()
