# Checks every number in 00-foundations/08-the-chain-rule.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

import math

r = lambda v, n=3: round(v, n)
y = lambda x: (3 * x + 1) ** 2
check("values", [3 * 2 + 1, y(2)], [7, 49])
check("nudge x by 0.001", [r(3 * 2.001 + 1), r(y(2.001), 6), r((y(2.001) - y(2)) / 0.001)], [7.003, 49.042009, 42.009])
check("chain rule", 2 * 7 * 3, 42)
check("two-sided nudge", r(nudge(y, 2)), 42)
long = lambda x: math.sqrt(2 * x * x + 1)
check("three links at 2", [2 ** 2, 2 * 4 + 1, long(2)], [4, 9, 3])
check("three link slopes", [4, 2, r(1 / 6)], [4, 2, 0.167])
check("three links multiplied", [r(4 * 2 / 6), r(nudge(long, 2))], [1.333, 1.333])
b = lambda x: (2 * x) * (x + 1)
check("two paths", [2 * 3, 3 + 1, b(3), 4 * 2, 6 * 1, r(nudge(b, 3))], [6, 4, 24, 8, 6, 14])
s = lambda x: 1 / (1 + math.exp(-x))
check("sigmoid values", [r(s(0)), r(s(2))], [0.5, 0.881])
check("sigmoid slopes", [r(s(x) * (1 - s(x))) for x in (0, 2)], [0.25, 0.105])
check("sigmoid nudged", [r(nudge(s, x)) for x in (0, 2)], [0.25, 0.105])
check("ten links", [r(0.25 ** 10, 9), 2 ** 10], [0.000000954, 1024])
check("check yourself", [r(nudge(lambda x: (2 * x - 1) ** 3, 2)), r(nudge(lambda x: math.exp(3 * x), 0))], [54, 3])
check("steps shown", [40 * 3, r(7.003 - 7), r(49.042009 - 49, 6), r(1 - 0.881), r(0.881 * 0.119)], [120, 0.003, 0.042009, 0.119, 0.105])

finish()
