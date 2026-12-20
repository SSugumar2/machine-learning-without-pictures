# Checks every number in 00-foundations/05-functions-and-their-shapes.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

import math

def changes(v):
    return [b - a for a, b in zip(v, v[1:])]

line = [2 * x + 1 for x in range(5)]
check("line", line + changes(line), [1, 3, 5, 7, 9, 2, 2, 2, 2])
sq = [x * x for x in range(-3, 4)]
check("square", sq, [9, 4, 1, 0, 1, 4, 9])
check("square, changes", changes(sq), [-5, -3, -1, 1, 3, 5])
check("square, changes of changes", changes(changes(sq)), [2] * 5)
check("cube", [x ** 3 for x in range(-2, 3)], [-8, -1, 0, 1, 8])
check("x cubed minus 3x", [x ** 3 - 3 * x for x in range(-2, 3)], [-2, 2, 0, -2, 2])
check("doubling", [2 ** x for x in range(5)], [1, 2, 4, 8, 16])
check("halving", [0.5 ** x for x in range(4)], [1, 0.5, 0.25, 0.125])
check("log base 2", [math.log2(x) for x in (1, 2, 4, 8)], [0, 1, 2, 3])
fare = lambda km: 30 if km <= 2 else 30 + 15 * (km - 2)
check("piecewise fare", [fare(k) for k in range(6)], [30, 30, 30, 45, 60, 75])
check("absolute value", [abs(x) for x in range(-2, 3)], [2, 1, 0, 1, 2])
check("sigmoid", [round(1 / (1 + math.exp(-x)), 2) for x in (-4, -2, 0, 2, 4)], [0.02, 0.12, 0.5, 0.88, 0.98])
check("sideways shift", [(x - 3) ** 2 for x in range(1, 6)], [4, 1, 0, 1, 4])
check("upward shift", [x * x + 5 for x in range(-2, 3)], [9, 6, 5, 6, 9])
check("stretch", [2 * x * x for x in range(-2, 3)], [8, 2, 0, 2, 8])
check("composition", [(2 * 3 + 1) ** 2, 2 * 3 ** 2 + 1], [49, 19])
check("inverse", (7 - 1) / 2, 3)
check("check yourself", [changes([5, 8, 11, 14]), changes([3, 6, 12, 24])], [3, 3, 3, 3, 6, 12])
check("s shape, changes", [round(b - a, 2) for a, b in zip([0.02, 0.12, 0.5, 0.88], [0.12, 0.5, 0.88, 0.98])], [0.1, 0.38, 0.38, 0.1])

finish()
