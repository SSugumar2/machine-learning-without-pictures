# Checks every number in 03-loss-and-cost-functions/03-absolute-losses.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


REAL, PRED = [10, 20, 30, 40], [12, 18, 33, 30]


def mae(real, pred):
    total = 0
    for y, p in zip(real, pred):
        total += abs(p - y)
    return total / len(real)


def pinball(real, pred, level):
    total = 0
    for y, p in zip(real, pred):
        gap = y - p
        total += level * gap if gap >= 0 else (level - 1) * gap
    return total / len(real)


check("sizes, mae", [[abs(p - y) for y, p in zip(REAL, PRED)], mae(REAL, PRED)],[2, 2, 3, 10, 4.25])
check("share of the last", r(10 / 17, 2),0.59)
check("curve", [abs(v) for v in (-3, -2, -1, 0, 1, 2, 3)],[3, 2, 1, 0, 1, 2, 3])
check("gradients", [r(nudge(lambda p: abs(p - y), q)) for y, q in zip(REAL, PRED)],[1, -1, 1, -1])
D = [2, 3, 4, 5, 30]
check("total size of errors", [[a, r(sum(abs(v - a) for v in D), 1)] for a in (3, 4, 5, 8.8)],[3, 31, 4, 30, 5, 31, 8.8, 42.4])
check("pinball, level 0.9", [r(pinball([25], [20], 0.9)), r(pinball([15], [20], 0.9))],[4.5, 0.5])
check("pinball, level 0.5", [pinball([25], [20], 0.5), pinball([15], [20], 0.5)],[2.5, 2.5])
T = list(range(1, 11))
check("best level 0.9 guess", [[a, r(pinball(T, [a] * 10, 0.9), 2)] for a in (5, 8, 9, 10, 11)],[5, 1.45, 8, 0.55, 9, 0.45, 10, 0.45, 11, 0.55])
check("mape", [r(sum(abs(p - y) / y for y, p in zip(REAL, PRED)) / 4 * 100, 2), [r(abs(p - y) / y * 100, 1) for y, p in zip(REAL, PRED)]],[16.25, 20, 10, 10, 25])
check("check yourself", [mae([5, 5], [6, 8]), sorted([1, 2, 9])[1]],[2, 2])

finish()
