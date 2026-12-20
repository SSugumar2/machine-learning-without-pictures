# Checks every number in 00-foundations/15-covariance-and-correlation.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

import math

x, y = [1, 2, 3, 4, 5], [52, 55, 61, 60, 72]
n = 5
r3 = lambda v, k=3: round(v, k)
mx, my = sum(x) / n, sum(y) / n
dx, dy = [v - mx for v in x], [v - my for v in y]
p = [a * b for a, b in zip(dx, dy)]
check("means", [mx, my], [3, 60])
check("differences in y", dy, [-8, -5, 1, 0, 12])
check("products", [p, sum(p)], [16, 5, 0, 0, 24, 45])
cov = sum(p) / n
sx, sy = math.sqrt(sum(v * v for v in dx) / n), math.sqrt(sum(v * v for v in dy) / n)
check("covariance", [cov, sum(p) / 4], [9, 11.25])
check("spreads", [r3(sx), sum(v * v for v in dy), r3(sy)], [1.414, 234, 6.841])
check("correlation", r3(cov / (sx * sy), 2), 0.93)
check("minutes in place of hours", [cov * 60, r3(cov * 60 / (sx * 60 * sy), 2)], [540, 0.93])
rank = [sorted(y).index(v) + 1 for v in y]
d2 = [(a - b) ** 2 for a, b in zip(x, rank)]
check("spearman", [rank, d2, 1 - 6 * sum(d2) / (n * (n * n - 1))], [1, 2, 4, 3, 5, 0, 0, 1, 1, 0, 0.9])
vx = [-2, -1, 0, 1, 2]
check("valley has no correlation", [sum(a * (a * a - 2) for a in vx), sum(a * a for a in vx) / 5], [0, 2])
check("slope link", [cov / sx ** 2, my - 4.5 * mx], [4.5, 46.5])
check("largest possible covariance", r3(sx * sy, 2), 9.67)
check("check yourself", sum(a * b for a, b in zip([-1, 0, 1], [2, 0, -2])), -4)
check("steps shown", [6 * 2, 5 * 24, 1 - 12 / 120], [12, 120, 0.9])

finish()
