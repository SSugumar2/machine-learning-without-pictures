# Checks every number in 00-foundations/12-eigenvalues-and-eigenvectors.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

import math

A = [[2, 1], [1, 2]]
go = lambda M, v: [sum(a * b for a, b in zip(row, v)) for row in M]
check("four inputs", [go(A, v) for v in ([1, 0], [0, 1], [1, 1], [1, -1])], [[2, 1], [1, 2], [3, 3], [1, -1]])
check("any length", go(A, [5, 5]), [15, 15])
check("equation is 0 at 1 and 3", [(2 - k) ** 2 - 1 for k in (1, 2, 3)], [0, -1, 0])
check("sum and product", [2 + 2, 2 * 2 - 1 * 1], [4, 3])
check("right angle", 1 * 1 + 1 * -1, 0)
v, seen, ratio = [1, 0], [], []
for _ in range(4):
    new = go(A, v)
    seen.append(new)
    ratio.append(round(new[0] / v[0], 2))
    v = new
check("repeated multiplication", seen, [[2, 1], [5, 4], [14, 13], [41, 40]])
check("growth each time", ratio, [2, 2.5, 2.8, 2.93])
check("split (3, 1)", [2 * 1 + 1 * 1, 2 * 1 + 1 * -1, go(A, [3, 1]), 2 * 3 + 1 * 1, 2 * 3 - 1 * 1], [3, 1, 7, 5, 7, 5])
check("quarter turn", go([[0, -1], [1, 0]], [1, 0]), [0, 1])
check("check yourself", [go([[4, 0], [0, 2]], [1, 0]), go([[4, 0], [0, 2]], [0, 1]), go([[4, 0], [0, 2]], [1, 1])], [4, 0, 0, 2, 4, 2])

finish()
