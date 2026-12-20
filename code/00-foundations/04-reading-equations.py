# Checks every number in 00-foundations/04-reading-equations.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

import math

x = [3, 5, 4]
check("sum", sum(x), 12)
check("sum of squares", sum(v * v for v in x), 50)
check("square of the sum", sum(x) ** 2, 144)
check("product", math.prod(x), 60)
check("average", sum(x) / len(x), 4)
check("double sum", sum(i * j for i in (1, 2) for j in (1, 2, 3)), 18)
check("order of working", [2 + 3 * 4 ** 2, (2 + 3) * 4 ** 2], [50, 80])
check("fractions", [12 / (2 + 4), 12 / 2 + 4], [2, 10])
check("finding x", (75 - 30) / 15, 3)
check("finding m", (75 - 30) / 3, 15)
check("average error to c", 67.5 - 15 * 2.5, 30)
check("check yourself", [sum(2 * v for v in (1, 4)), (26 - 6) / 4], [10, 5])

finish()
