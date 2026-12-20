# Checks every number in 12-time-series-and-survival/06-acf-and-pacf.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
from statsmodels.tsa.stattools import acf, pacf
E2 = [1.0, 0.5, 0.8, -0.2, -0.6, -0.9, -0.3, 0.4, 0.7, 0.2, -0.5, -0.8]
# an AR(1) series made from these shocks, phi 0.7
Y = [E2[0]]
for e in E2[1:]:
    Y.append(0.7 * Y[-1] + e)


def acf_hand(y, k):
    m = sum(y) / len(y)
    top = sum((y[t] - m) * (y[t - k] - m) for t in range(k, len(y)))
    return top / sum((v - m) ** 2 for v in y)


check("the series", [r(v, 3) for v in Y],[1, 1.2, 1.64, 0.948, 0.064, -0.855, -0.899, -0.229, 0.54, 0.578, -0.096, -0.867])
check("acf by hand, lags 1 to 4", [r(acf_hand(Y, k)) for k in range(1, 5)],[0.622, 0.056, -0.334, -0.315])
check("same as statsmodels", [r(v) for v in acf(Y, nlags=4)[1:]],[0.622, 0.056, -0.334, -0.315])
check("pacf, lags 1 to 3", [r(v) for v in pacf(Y, nlags=3, method="ywm")[1:]],[0.622, -0.538, -0.121])
check("band for 12 values: 1.96 / sqrt(12)", r(1.96 / math.sqrt(12), 3),0.566)
rng = np.random.default_rng(0)
e = rng.normal(size=2000)
ar = [0.0]
for v in e[1:]:
    ar.append(0.7 * ar[-1] + v)
ma = [e[0]] + [e[t] + 0.6 * e[t - 1] for t in range(1, 2000)]
check("long AR(1), phi 0.7: acf lags 1 to 4", [r(v, 2) for v in acf(ar, nlags=4)[1:]],[0.7, 0.49, 0.35, 0.24])
check("theory for AR(1): 0.7^k", [r(0.7 ** k, 2) for k in range(1, 5)],[0.7, 0.49, 0.34, 0.24])
check("long AR(1): pacf lags 1 to 3", [r(v, 2) for v in pacf(ar, nlags=3)[1:]],[0.7, 0.01, 0.01])
check("long MA(1), theta 0.6: acf lags 1 to 3", [r(v, 2) for v in acf(ma, nlags=3)[1:]],[0.43, 0, 0.02])
check("theory for MA(1): 0.6 / (1 + 0.36)", r(0.6 / 1.36, 2),0.44)
check("long MA(1): pacf lags 1 to 3", [r(v, 2) for v in pacf(ma, nlags=3)[1:]],[0.43, -0.23, 0.16])
check("band for 2000 values", r(1.96 / math.sqrt(2000), 3),0.044)
check("check yourself", [r(0.5 ** 3, 3), r(1.96 / 10, 3)],[0.125, 0.196])

finish()
