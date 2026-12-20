# Checks every number in 12-time-series-and-survival/04-regression-forecasts.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


T = list(range(1, 17))
SEASON = [10, -5, -15, 10]
NOISE = [2, -1, 0, 1, -2, 1, 0, -1, 1, 0, -2, 2, 0, 1, -1, 0]
Y = [100 + 5 * t + SEASON[(t - 1) % 4] + e for t, e in zip(T, NOISE)]

import numpy as np
TR = 12
t = np.array(T[:TR], float)
y = np.array(Y[:TR], float)
D = np.array([[1.0 if (k - 1) % 4 == q else 0.0 for q in range(1, 4)] for k in T])


def fit(cols, target):
    X = np.column_stack(cols)
    return np.linalg.lstsq(X, target, rcond=None)[0]


ones = np.ones(TR)
b_lin = fit([ones, t], y)
check("linear trend: start and slope", [r(v, 3) for v in b_lin],[100.924, 4.871])
b_quad = fit([ones, t, t * t], y)
check("quadratic trend parts", [r(v, 4) for v in b_quad],[104.8864, 3.1726, 0.1306])
b_exp = fit([ones, t], np.log(y))
check("exponential trend: e^start, growth per quarter", [r(math.exp(b_exp[0]), 2), r(math.exp(b_exp[1]), 4)],[103.1, 1.0376])
b_s = fit([ones, t, D[:TR, 0], D[:TR, 1], D[:TR, 2]], y)
check("linear trend + quarter dummies: start, slope, q2, q3, q4", [r(v, 3) for v in b_s],[110.49, 4.969, -15.302, -25.938, 0.427])
tt = np.array(T[TR:], float)
fs = b_s[0] + b_s[1] * tt + D[TR:] @ b_s[2:]
check("forecasts 13 to 16 with season", [r(v, 2) for v in fs],[175.08, 164.75, 159.08, 190.42])
check("forecasts 13 to 16 with linear trend only", [r(b_lin[0] + b_lin[1] * v, 2) for v in tt],[164.24, 169.11, 173.98, 178.85])
check("mae: trend only, trend + season", [r(np.mean(np.abs(b_lin[0] + b_lin[1] * tt - Y[TR:])), 2), r(np.mean(np.abs(fs - Y[TR:])), 2)],[10, 0.46])
b_m = fit([ones, t, D[:TR, 0], D[:TR, 1], D[:TR, 2]], np.log(y))
check("multiplicative: quarter factors from e^parts", [r(math.exp(v), 3) for v in b_m[2:]],[0.887, 0.816, 0.994])
fm = np.exp(b_m[0] + b_m[1] * tt + D[TR:] @ b_m[2:])
check("multiplicative forecasts 13 to 16", [r(v, 2) for v in fm],[182.07, 167.79, 160.28, 202.85])
check("check yourself", [100 + 5 * 20 - 15, r(math.log(1.05), 4)],[185, 0.0488])

finish()
