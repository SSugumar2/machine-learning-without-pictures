# Checks every number in 01-data-preparation/03-outliers.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


TIMES = [12, 14, 15, 15, 16, 17, 18, 60]


def quantile(values, q):
    s = sorted(values)
    place = (len(s) - 1) * q
    low = int(place)
    high = min(low + 1, len(s) - 1)
    return s[low] + (place - low) * (s[high] - s[low])


def iqr_limits(values, factor=1.5):
    q1, q3 = quantile(values, 0.25), quantile(values, 0.75)
    return q1 - factor * (q3 - q1), q3 + factor * (q3 - q1)


def z_scores(values):
    m = sum(values) / len(values)
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / len(values))
    return [(v - m) / sd for v in values]


def robust_z(values):
    med = quantile(values, 0.5)
    mad = quantile([abs(v - med) for v in values], 0.5)
    return [0.6745 * (v - med) / mad for v in values]


def cap(values, low, high):
    return [min(max(v, low), high) for v in values]


q1, q3 = quantile(TIMES, 0.25), quantile(TIMES, 0.75)
check("quartiles", [q1, q3, q3 - q1],[14.75, 17.25, 2.5])
check("iqr limits", list(iqr_limits(TIMES)),[11, 21])
check("mean and sd", [r(sum(TIMES) / 8, 2), r(math.sqrt(sum((v - 20.875) ** 2 for v in TIMES) / 8), 2)],[20.88, 14.89])
check("z scores", [r(z, 2) for z in z_scores(TIMES)],[-0.6, -0.46, -0.39, -0.39, -0.33, -0.26, -0.19, 2.63])
check("mean and sd without 60", [r(sum(TIMES[:7]) / 7, 2), r(math.sqrt(sum((v - sum(TIMES[:7]) / 7) ** 2 for v in TIMES[:7]) / 7), 2)],[15.29, 1.83])
check("median and mad", [quantile(TIMES, 0.5), quantile([abs(v - 15.5) for v in TIMES], 0.5)],[15.5, 1.5])
check("robust z", [r(z, 2) for z in robust_z(TIMES)],[-1.57, -0.67, -0.22, -0.22, 0.22, 0.67, 1.12, 20.01])
check("capped at the iqr limits", cap(TIMES, *iqr_limits(TIMES)),[12, 14, 15, 15, 16, 17, 18, 21])
check("means: raw, capped, trimmed", [r(sum(TIMES) / 8, 2), r(sum(cap(TIMES, *iqr_limits(TIMES))) / 8, 2), r(sum(sorted(TIMES)[1:-1]) / 6, 2)],[20.88, 16, 15.83])
check("z of 60 among 100 times of 15.5", r(z_scores([15.5] * 100 + [60])[-1], 2), 10)
check("check yourself", [list(iqr_limits([2, 4, 6, 8, 10])), 30 > 12],[-2, 14, True])
check("largest possible z with 8 and 101 values", [r(math.sqrt(7), 2), r(math.sqrt(100), 2)], [2.65, 10])

finish()
