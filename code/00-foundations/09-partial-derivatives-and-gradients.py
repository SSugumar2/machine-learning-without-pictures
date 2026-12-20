# Checks every number in 00-foundations/09-partial-derivatives-and-gradients.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

import math

r = lambda v, n=4: round(v, n)
f = lambda x, y: x * x + 3 * x * y
check("value", f(2, 1), 10)
check("partials", [r(nudge(lambda x: f(x, 1), 2)), r(nudge(lambda y: f(2, y), 1))], [7, 6])
check("nudges of 0.01", [r(f(2.01, 1)), r(f(2, 1.01))], [10.0701, 10.06])
n = math.hypot(7, 6)
check("length of the gradient", r(n, 2), 9.22)
def rise(a, b):
    k = 0.01 / math.hypot(a, b)
    return r(f(2 + k * a, 1 + k * b) - f(2, 1), 3)
check("rise in four directions", [rise(1, 0), rise(0, 1), rise(7, 6), rise(-7, -6)], [0.07, 0.06, 0.092, -0.092])
check("level direction", abs(rise(6, -7)) < 0.0005, True)
check("dot with unit direction", [7 * 1 + 6 * 0, r((7 * 7 + 6 * 6) / n, 2)], [7, 9.22])
a = lambda x, y: x + 2 * y
b = lambda x, y: x * y
J = [[nudge(lambda x: g(x, 1), 3), nudge(lambda y: g(3, y), 1)] for g in (a, b)]
check("jacobian at (3, 1)", [[r(v) for v in row] for row in J], [[1, 2], [1, 3]])
fx = lambda x, y: 2 * x + 3 * y
fy = lambda x, y: 3 * x
H = [[nudge(lambda x: g(x, 1), 2), nudge(lambda y: g(2, y), 1)] for g in (fx, fy)]
check("hessian", [[r(v) for v in row] for row in H], [[2, 3], [3, 0]])
check("check yourself", [r(nudge(lambda x: x * x * 3, 1)), r(nudge(lambda y: 1 * y, 3))], [6, 1])
check("steps shown", [r(10.0701 - 10), 2 * 2 + 3 * 1, 3 * 2], [0.0701, 7, 6])

finish()
