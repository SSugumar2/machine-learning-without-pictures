# Checks every number in 05-gradient-descent-and-optimisers/09-the-adam-family.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def adam_step(w, g, decay_in_slope=0.0, decay_apart=0.0, rate=0.1):
    """One first step of Adam, with weight decay in two different places."""
    g = g + decay_in_slope * w
    w = w - rate * decay_apart * w
    return w - rate * g / (abs(g) + 1e-8)      # in step 1 the fair averages are g and g squared


check("plain adam, first step from 1", [r(adam_step(1, 10), 4), r(adam_step(1, -10), 4)],[0.9, 1.1])
check("decay inside the slope", [r(adam_step(1, 10, decay_in_slope=0.1), 4), r(adam_step(1, -10, decay_in_slope=0.1), 4)],[0.9, 1.1])
check("decay apart, adamw", [r(adam_step(1, 10, decay_apart=0.1), 4), r(adam_step(1, -10, decay_apart=0.1), 4)],[0.89, 1.09])


def step_sizes(gradients, keep_largest=False, rate=0.1, b1=0.9, b2=0.9):
    m, v, largest, out = 0.0, 0.0, 0.0, []
    for g in gradients:
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        largest = max(largest, v)
        out.append(rate * m / (math.sqrt(largest if keep_largest else v) + 1e-8))
    return out


G = [10] + [0.1] * 40
check("after one large slope: adam, steps 1, 10, 20, 40", [r(step_sizes(G)[k - 1], 4) for k in (1, 10, 20, 40)],[0.0316, 0.0228, 0.019, 0.0275])
check("after one large slope: amsgrad", [r(step_sizes(G, True)[k - 1], 4) for k in (1, 10, 20, 40)],[0.0316, 0.0142, 0.007, 0.0036])


def adamax_scale(gradients, b2=0.999):
    u = 0.0
    for g in gradients:
        u = max(b2 * u, abs(g))
    return u


check("adamax scale", [r(adamax_scale(G[:k]), 3) for k in (1, 2, 41)],[10, 9.99, 9.608])


def nadam_direction(m, g, b1=0.9):
    return b1 * m + (1 - b1) * g


check("nadam looks ahead", [r(nadam_direction(0.6, 0.0)), r(0.9 * 0.6 + 0.1 * 6), r(nadam_direction(0.9 * 0.6 + 0.1 * 6, 6))],[0.54, 1.14, 1.626])
check("decay alone for 100 steps", r((1 - 0.1 * 0.1) ** 100),0.366)
check("check yourself", [r(2 - 0.01 * 0.5 * 2, 3)],1.99)
check("steps shown", [10 + 0.1 * 1, r(1 - 0.1 * 0.1)], [10.1, 0.99])

finish()
