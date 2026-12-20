# Checks every number in 03-loss-and-cost-functions/02-squared-losses.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


REAL, PRED = [10, 20, 30, 40], [12, 18, 33, 30]


def mse(real, pred):
    total = 0
    for y, p in zip(real, pred):
        total += (p - y) ** 2
    return total / len(real)


def rmse(real, pred):
    return math.sqrt(mse(real, pred))


def msle(real, pred):
    total = 0
    for y, p in zip(real, pred):
        total += (math.log(1 + p) - math.log(1 + y)) ** 2
    return total / len(real)


e = [p - y for y, p in zip(REAL, PRED)]
check("errors, squares, total", [e, [v * v for v in e], sum(v * v for v in e)],[2, -2, 3, -10, 4, 4, 9, 100, 117])
check("mse, rmse", [mse(REAL, PRED), r(rmse(REAL, PRED), 2)],[29.25, 5.41])
check("without the last", [r(17 / 3, 2), r(math.sqrt(17 / 3), 2)],[5.67, 2.38])
check("share of the last", r(100 / 117, 2),0.85)
check("curve", [v * v for v in (-3, -2, -1, 0, 1, 2, 3)],[9, 4, 1, 0, 1, 4, 9])
check("gradients for each prediction", [2 * v / 4 for v in e],[1, -1, 1.5, -5])
check("nudge on prediction 4", r(nudge(lambda p: mse(REAL, [12, 18, 33, p]), 30)),-5)
check("same ratio, squared", [(110 - 100) ** 2, (1100 - 1000) ** 2],[100, 10000])
check("same ratio, log", [r(msle([100], [110]), 4), r(msle([1000], [1100]), 4)],[0.0089, 0.0091])
check("half and one and a half", [r(msle([100], [50])), r(msle([100], [150]))],[0.467, 0.162])
check("best constant for 2, 3, 4, 5, 30", [sum([2, 3, 4, 5, 30]) / 5, [r(sum((v - a) ** 2 for v in (2, 3, 4, 5, 30)), 1) for a in (4, 8.8, 12)]],[8.8, 682, 566.8, 618])
check("check yourself", [mse([5, 5], [6, 8]), r(rmse([5, 5], [6, 8]), 2)],[5, 2.24])

finish()
