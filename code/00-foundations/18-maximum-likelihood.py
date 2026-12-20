# Checks every number in 00-foundations/18-maximum-likelihood.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

import math

r = lambda v, n=6: round(v, n)
L = lambda p: p ** 7 * (1 - p) ** 3
grid = (0.5, 0.6, 0.7, 0.8, 0.9)
check("likelihood", [r(L(p)) for p in grid], [0.000977, 0.001792, 0.002224, 0.001678, 0.000478])
check("log likelihood", [r(math.log(L(p)), 2) for p in grid], [-6.93, -6.32, -6.11, -6.39, -7.65])
check("slope of the log is 0 at 0.7", r(7 / 0.7 - 3 / 0.3), 0)
check("slopes on each side", [r(7 / p - 3 / (1 - p), 2) for p in (0.6, 0.8)], [4.17, -6.25])
data = [4, 6, 8]
check("squared errors", [sum((x - m) ** 2 for x in data) for m in (5, 6, 7)], [11, 8, 11])
norm = lambda m: math.prod(math.exp(-(x - m) ** 2 / 2) / math.sqrt(2 * math.pi) for x in data)
check("normal likelihood is largest at the mean", max((5, 6, 7), key=norm), 6)
check("normal log likelihood", [r(math.log(norm(m)), 2) for m in (5, 6, 7)], [-8.26, -6.76, -8.26])
check("map", [r((7 + 2) / (10 + 4), 3), r((700 + 2) / (1000 + 4), 3)], [0.643, 0.699])
check("map, three tosses", [3 / 3, r((3 + 2) / (3 + 4), 3)], [1, 0.714])
check("cross-entropy from likelihood", [r(math.log(0.9), 3), r(math.log(0.8), 3), r(math.log(0.7), 3), r(-(math.log(0.9) + math.log(0.8) + math.log(0.7)) / 3, 3)], [-0.105, -0.223, -0.357, 0.228])
check("check yourself", [2 / 8, (10 + 14) / 2], [0.25, 12])

finish()
