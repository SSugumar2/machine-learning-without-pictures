# Checks every number in 05-gradient-descent-and-optimisers/10-coordinate-subgradient-proximal-and-projected-descent.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def coordinate_descent(x, y, rounds):
    """Lowest point of x^2 + y^2 + x*y - 5x - 4y, one knob at a time."""
    path = [(x, y)]
    for _ in range(rounds):
        x = (5 - y) / 2
        path.append((x, y))
        y = (4 - x) / 2
        path.append((x, y))
    return path


def soft_threshold(value, amount):
    if value > amount:
        return value - amount
    if value < -amount:
        return value + amount
    return 0.0


def proximal_descent(target, penalty, w, rate, steps):
    """Lowest point of 0.5*(w - target)^2 + penalty*|w|."""
    path = [w]
    for _ in range(steps):
        w = w - rate * (w - target)
        w = soft_threshold(w, rate * penalty)
        path.append(w)
    return path


def projected_descent(target, limit, w, rate, steps):
    """Lowest point of (w - target)^2, with w at most limit."""
    path = [w]
    for _ in range(steps):
        w = w - rate * 2 * (w - target)
        w = min(w, limit)
        path.append(w)
    return path


check("coordinate descent", [[r(v, 4) for v in p] for p in coordinate_descent(0, 0, 3)],[0, 0, 2.5, 0, 2.5, 0.75, 2.125, 0.75, 2.125, 0.9375, 2.0312, 0.9375, 2.0312, 0.9844])
f = lambda x, y: x * x + y * y + x * y - 5 * x - 4 * y
check("costs", [r(f(*p), 4) for p in coordinate_descent(0, 0, 3)],[0, -6.25, -6.8125, -6.9531, -6.9883, -6.9971, -6.9993])
check("bottom", [2 * 2 + 1, 2 + 2 * 1, f(2, 1)],[5, 4, -7])
w, fixed, falling = 0.0, [], []
for k in range(1, 11):
    w += 0.7 if w < 3 else -0.7
    fixed.append(r(w, 2))
check("subgradient, fixed step 0.7", fixed,[0.7, 1.4, 2.1, 2.8, 3.5, 2.8, 3.5, 2.8, 3.5, 2.8])
w = 0.0
for k in range(1, 201):
    w += (2 / k) * (1 if w < 3 else -1)
    falling.append(w)
check("subgradient, steps 2/k", [r(falling[k - 1], 3) for k in (1, 2, 3, 4, 10, 50, 200)],[2, 3, 2.333, 2.833, 2.958, 3, 3])
check("soft threshold 1", [soft_threshold(v, 1) for v in (5, 1.5, 0.6, -0.3, -3)],[4, 0.5, 0, 0, -2])
check("proximal, target 5", [r(v, 4) for v in proximal_descent(5, 1, 0.0, 0.5, 5)],[0, 2, 3, 3.5, 3.75, 3.875])
check("proximal, target 0.6", [r(v, 4) for v in proximal_descent(0.6, 1, 2.0, 0.5, 4)],[2, 0.8, 0.2, 0, 0])
check("by trying", [min((0.5 * (k / 100 - 5) ** 2 + abs(k / 100), k / 100) for k in range(-300, 700))[1], min((0.5 * (k / 100 - 0.6) ** 2 + abs(k / 100), k / 100) for k in range(-300, 700))[1]],[4, 0])
check("projected", [r(v, 3) for v in projected_descent(5, 3, 0.0, 0.2, 4)],[0, 2, 3, 3, 3])
check("check yourself", [soft_threshold(-2.5, 2), soft_threshold(1.9, 2)],[-0.5, 0])
check("steps shown", [r(2 / 3), r(2 - 0.2 * 2 * (2 - 5))], [0.667, 3.2])

finish()
