# Checks every number in 01-data-preparation/04-scaling.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


KM = [1, 2, 3, 4, 10]
INCOME = [20000, 35000, 30000, 50000, 40000]


def min_max(v):
    lo, hi = min(v), max(v)
    return [(a - lo) / (hi - lo) for a in v]


def standard(v):
    m = sum(v) / len(v)
    sd = math.sqrt(sum((a - m) ** 2 for a in v) / len(v))
    return [(a - m) / sd for a in v]


def robust(v):
    s = sorted(v)
    q = lambda p: s[int((len(s) - 1) * p)] + ((len(s) - 1) * p % 1) * (s[min(int((len(s) - 1) * p) + 1, len(s) - 1)] - s[int((len(s) - 1) * p)])
    return [(a - q(0.5)) / (q(0.75) - q(0.25)) for a in v]


def max_abs(v):
    top = max(abs(a) for a in v)
    return [a / top for a in v]


def unit_length(row):
    size = math.sqrt(sum(a * a for a in row))
    return [a / size for a in row]


def distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


check("raw distances from person 1 to 2 and to 5", [r(distance((1, 20000), (2, 35000)), 1), r(distance((1, 20000), (10, 40000)), 1)],[15000, 20000])
check("min-max km", [r(v, 3) for v in min_max(KM)],[0, 0.111, 0.222, 0.333, 1])
check("min-max income", [r(v, 3) for v in min_max(INCOME)],[0, 0.5, 0.333, 1, 0.667])
check("standard km", [r(v, 2) for v in standard(KM)],[-0.95, -0.63, -0.32, 0, 1.9])
check("km mean and sd", [sum(KM) / 5, r(math.sqrt(sum((a - 4) ** 2 for a in KM) / 5), 3)],[4, 3.162])
check("robust km", [r(v, 2) for v in robust(KM)],[-1, -0.5, 0, 0.5, 3.5])
check("max-abs of -4, 2, 8", max_abs([-4, 2, 8]),[-0.5, 0.25, 1])
check("unit length rows", [unit_length([3, 4]), [r(v, 3) for v in unit_length([1, 1])]],[0.6, 0.8, 0.707, 0.707])
A = [(a, b) for a, b in zip(min_max(KM), min_max(INCOME))]
check("scaled distances from person 1 to 2 and to 5", [r(distance(A[0], A[1]), 3), r(distance(A[0], A[4]), 3)],[0.512, 1.202])
train, new = [1, 2, 3, 4], [10]
m, sd = 2.5, math.sqrt(1.25)
check("fit on train, use on new", [r(sd, 3), r((10 - m) / sd, 2)],[1.118, 6.71])
check("leak: mean of all five", sum(KM) / 5,4)
import numpy as np
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
col = np.array(KM, float).reshape(-1, 1)
check("same as scikit-learn", [[r(v, 2) for v in StandardScaler().fit_transform(col).ravel()], [r(v, 2) for v in RobustScaler().fit_transform(col).ravel()], [r(v, 3) for v in MinMaxScaler().fit_transform(col).ravel()]],[-0.95, -0.63, -0.32, 0, 1.9, -1, -0.5, 0, 0.5, 3.5, 0, 0.111, 0.222, 0.333, 1])
check("check yourself", [min_max([10, 20, 30]), standard([2, 4, 6])[0] < 0],[0, 0.5, 1, True])

finish()
