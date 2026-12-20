# Checks every number in 00-foundations/20-the-shape-of-a-cost-surface.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

r = lambda v, n=2: round(v, n) + 0.0
f = lambda x: x ** 4 - 4 * x ** 2 + x
g = lambda x: 4 * x ** 3 - 8 * x + 1
check("two valleys", [r(f(x)) for x in (-2, -1.5, -1, 0, 1, 1.5, 2)], [-2, -5.44, -4, 0, -2, -2.44, 2])
def descend(x, rate=0.05, steps=200):
    for _ in range(steps):
        x -= rate * g(x)
    return x
check("from 2 and from -2", [r(descend(2)), r(f(descend(2))), r(descend(-2)), r(f(descend(-2)))], [1.35, -2.62, -1.47, -5.44])
check("top between them", [r(f(0.13)), abs(r(g(0.126), 1))], [0.06, 0])
check("curvature signs", [12 * 1.35 ** 2 - 8 > 0, 12 * 0.13 ** 2 - 8 > 0], [True, False])
c = lambda x: x * x
check("convex test", [(c(-1) + c(3)) / 2, c(1)], [5, 1])
check("not convex", [r((f(-1.5) + f(1.5)) / 2), f(0)], [-3.94, 0])
s = lambda x, y: x * x - y * y
check("saddle", [s(1, 0), s(-1, 0), s(0, 1), s(0, -1), s(0, 0)], [1, 1, -1, -1, 0])
v = lambda x, y: x * x + 25 * y * y
check("ravine", [v(1, 0), v(0, 1), v(0, 0)], [1, 25, 0])
def path(rate, n):
    x, y, out = 10.0, 1.0, []
    for _ in range(n):
        x, y = x - rate * 2 * x, y - rate * 50 * y
        out.append((r(x), r(y)))
    return out
check("ravine path, rate 0.035", path(0.035, 4), [(9.3, -0.75), (8.65, 0.56), (8.04, -0.42), (7.48, 0.32)])
check("ravine path, rate 0.05", path(0.05, 3), [(9, -1.5), (8.1, 2.25), (7.29, -3.38)])
import math
sg = lambda x: 1 / (1 + math.exp(-x))
check("plateau slopes", [round(sg(x) * (1 - sg(x)), 5) for x in (0, 5, 10)], [0.25, 0.00665, 0.00005])
check("bending and rate limit", [50 / 2, 2 / 50, abs(1 - 0.035 * 50) < 1, abs(1 - 0.05 * 50) < 1], [25, 0.04, True, False])
check("check yourself", [(c(0) + c(4)) / 2, c(2)], [8, 4])

finish()
