# Checks every number in 12-time-series-and-survival/05-stationarity-and-differencing.md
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
from statsmodels.tsa.stattools import adfuller


def diff(v, lag=1):
    return [b - a for a, b in zip(v[:-lag], v[lag:])]


d1 = diff(Y)
d4 = diff(Y, 4)
d41 = diff(d4)
check("first differences", d1,[-13, -4, 31, 2, -7, -6, 29, 7, -11, -7, 34, 3, -9, -7, 31])
check("seasonal differences, lag 4", d4,[16, 22, 20, 18, 23, 19, 18, 23, 19, 21, 21, 18])
check("mean of first and second half: sales, seasonal differences", [r(np.mean(Y[:8]), 2), r(np.mean(Y[8:]), 2), r(np.mean(d4[:6]), 2), r(np.mean(d4[6:]), 2)],[122.5, 162.62, 19.67, 20])
check("seasonal then first differences", d41,[6, -2, -2, 5, -4, -1, 5, -4, 2, 0, -3])
# random walk and white noise, 200 steps
rng = np.random.default_rng(0)
e = rng.normal(size=200)
walk = np.cumsum(e)
p_walk = adfuller(walk, maxlag=0, regression="c", autolag=None)
p_diff = adfuller(np.diff(walk), maxlag=0, regression="c", autolag=None)
check("adf statistic and p-value: random walk", [r(p_walk[0], 2), r(p_walk[1], 2)],[-1.67, 0.45])
check("adf statistic and p-value: its differences", [r(p_diff[0], 2), r(p_diff[1], 4)],[-13.45, 0])
check("5 percent critical value", r(p_walk[4]["5%"], 2),-2.88)
# the same statistic by hand: regress change on previous value
dy = np.diff(walk)
X = np.column_stack([np.ones(199), walk[:-1]])
b, *_ = np.linalg.lstsq(X, dy, rcond=None)
res = dy - X @ b
s2 = res @ res / (199 - 2)
se = math.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
check("by hand: gamma and its t value", [r(b[1], 4), r(b[1] / se, 2)],[-0.0253, -1.67])
check("check yourself", diff([3, 5, 9, 15]),[2, 4, 6])

finish()
