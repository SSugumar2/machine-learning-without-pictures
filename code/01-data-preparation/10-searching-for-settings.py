# Checks every number in 01-data-preparation/10-searching-for-settings.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import random


def score(rate_power, depth):
    """A made-up validation score. Only the learning rate matters much."""
    return 0.9 - 0.04 * (rate_power + 2.5) ** 2 - 0.002 * (depth - 4) ** 2


def grid(values_a, values_b):
    return [(a, b) for a in values_a for b in values_b]


def best(points):
    return max(points, key=lambda p: score(*p))


G = grid([-4, -3, -2, -1], [2, 4, 6, 8])
check("grid size", len(G),16)
check("grid best", [list(best(G)), r(score(*best(G)), 4)],[-3, 4, 0.89])
check("different rates tried by grid", len({a for a, _ in G}),4)
rng = random.Random(3)
R = [(r(rng.uniform(-4, -1), 2), rng.choice([2, 4, 6, 8])) for _ in range(16)]
check("different rates tried by random", len({a for a, _ in R}),16)
check("random best", [list(best(R)), r(score(*best(R)), 4)],[-2.81, 4, 0.8962])
check("true best", [r(score(-2.5, 4), 4)],0.9)
tries = [(-4, score(-4, 4)), (-3, score(-3, 4)), (-1, score(-1, 4))]
xs, ys = [t[0] for t in tries], [t[1] for t in tries]
w = solve([[1, x, x * x] for x in xs], ys)
check("parabola through three tries", [r(v, 4) for v in w],[0.65, -0.2, -0.04])
check("next try: its top", r(-w[1] / (2 * w[2]), 3),-2.5)
check("scores of the tries", [r(y, 4) for y in ys],[0.81, 0.89, 0.81])
check("fits with 5 folds", [16 * 5, 4 * 4 * 4 * 5],[80, 320])
check("log scale values", [10 ** p for p in (-4, -3, -2, -1)],[0.0001, 0.001, 0.01, 0.1])
check("check yourself", [3 * 4 * 5, 3 * 4 * 5 * 3],[60, 180])

finish()
