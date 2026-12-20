# Checks every number in 00-foundations/07-derivatives-by-the-nudge-test.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

import math

r = lambda v, n=4: round(v, n)
f = lambda x: x * x
check("nudges at 3", [r((f(3 + d) - f(3)) / d) for d in (1, 0.1, 0.01, 0.001)], [7, 6.1, 6.01, 6.001])
check("nudge both sides", r((f(3.01) - f(2.99)) / 0.02), 6)
check("slopes of x squared", [r(nudge(f, x)) + 0.0 for x in (-2, -1, 0, 1, 2, 3)], [-4, -2, 0, 2, 4, 6])
check("touching line at 3", [6 * x - 9 for x in (2, 3, 4)], [3, 9, 15])
check("constant", r(nudge(lambda x: 5, 2)), 0)
check("cube at 2", r(nudge(lambda x: x ** 3, 2)), 12)
check("constant multiple at 2", r(nudge(lambda x: 5 * x ** 3, 2)), 60)
check("sum at 2", r(nudge(lambda x: x ** 3 + x ** 2, 2)), 16)
check("product at 2", r(nudge(lambda x: x ** 2 * (x + 1), 2)), 16)
check("rectangle", [2.1 * 5.1 - 2 * 5, 2 * 0.1 + 5 * 0.1, 0.1 * 0.1], [0.71, 0.7, 0.01])
check("quotient at 1", r(nudge(lambda x: x / (x + 1), 1)), 0.25)
check("e to the x", [r(nudge(math.exp, x), 2) for x in (0, 1, 2)], [1, 2.72, 7.39])
check("natural log", [r(nudge(math.log, x)) for x in (1, 2, 4)], [1, 0.5, 0.25])
check("one over x at 2", r(nudge(lambda x: 1 / x, 2)), -0.25)
g = lambda x: 2 * x
check("second derivative of x squared", [r(nudge(g, x)) for x in (-1, 0, 2)], [2, 2, 2])
check("relu slopes", [r(nudge(lambda x: max(0, x), x)) for x in (-1, 1)], [0, 1])
check("check yourself", [r(nudge(lambda x: 4 * x * x + 3 * x, 1)), r(nudge(lambda x: x ** 4, 1))], [11, 4])
check("steps shown", [r(3.1 ** 2), r(3.1 ** 2 - 9), r(2.99 ** 2), r(3.01 ** 2), r(3.01 ** 2 - 2.99 ** 2), r(2.1 * 5.1), r(0.1 * 2)], [9.61, 0.61, 8.9401, 9.0601, 0.12, 10.71, 0.2])

finish()
