# Checks every number in 00-foundations/10-vectors.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

import math

dot = lambda a, b: sum(x * y for x, y in zip(a, b))
size = lambda a: math.sqrt(dot(a, a))
cos = lambda a, b: dot(a, b) / (size(a) * size(b))
r = lambda v, n=3: round(v, n)
v = [3, 4]
check("add, subtract, stretch", [[3 + 1, 4 + 2], [3 - 1, 4 - 2], [2 * 3, 2 * 4]], [4, 6, 2, 2, 6, 8])
check("three lengths", [size(v), sum(map(abs, v)), max(map(abs, v))], [5, 7, 4])
check("unit vector", [[x / 5 for x in v], r(size([0.6, 0.8]))], [0.6, 0.8, 1])
check("dot product", dot([1, 2, 3], [4, 5, 6]), 32)
check("bill", dot([2, 3, 1], [10, 20, 50]), 130)
check("same direction", [dot(v, [6, 8]), r(cos(v, [6, 8]))], [50, 1])
check("right angle", [dot(v, [-4, 3]), r(cos(v, [-4, 3]))], [0, 0])
check("opposite", r(cos(v, [-3, -4])), -1)
check("45 degrees", [r(cos([1, 0], [1, 1])), r(math.degrees(math.acos(cos([1, 0], [1, 1]))))], [0.707, 45])
check("close directions", [dot(v, [4, 3]), cos(v, [4, 3])], [24, 0.96])
check("derivation numbers", [2, 25 + 25 - 2 * 24], [2, 2])
A, B, C = [5, 1, 0], [10, 2, 0], [0, 1, 5]
check("taste vectors", [r(cos(A, B)), r(cos(A, C), 2), r(size([x - y for x, y in zip(A, B)]), 2), r(size([x - y for x, y in zip(A, C)]), 2)], [1, 0.04, 5.1, 7.07])
check("shadow", dot(v, [1, 0]), 3)
check("check yourself", [size([6, 8]), dot([1, 2], [2, -1]), 6 + 8], [10, 0, 14])

finish()
