# Checks every number in 12-time-series-and-survival/07-ar-ma-and-arma.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
E = [1.0, -0.5, 0.8, -1.2, 0.3, 0.0, 0.0, 0.0]
PHI, THETA = 0.6, 0.5
ar = [E[0]]
for e in E[1:]:
    ar.append(PHI * ar[-1] + e)
ma = [E[0]] + [E[t] + THETA * E[t - 1] for t in range(1, len(E))]
arma = [E[0]]
for t in range(1, len(E)):
    arma.append(PHI * arma[-1] + E[t] + THETA * E[t - 1])
check("shocks", E,[1, -0.5, 0.8, -1.2, 0.3, 0, 0, 0])
check("AR(1), phi 0.6", [r(v, 4) for v in ar],[1, 0.1, 0.86, -0.684, -0.1104, -0.0662, -0.0397, -0.0238])
check("MA(1), theta 0.5", [r(v, 4) for v in ma],[1, 0, 0.55, -0.8, -0.3, 0.15, 0, 0])
check("ARMA(1,1)", [r(v, 4) for v in arma],[1, 0.6, 0.91, -0.254, -0.4524, -0.1214, -0.0729, -0.0437])
check("AR(1) forecasts after the last value: 1, 2, 3 steps", [r(ar[-1] * PHI ** h, 5) for h in (1, 2, 3)],[-0.01431, -0.00858, -0.00515])
check("AR(1) with mean 10, last value 14: forecasts 1 to 3", [r(10 + 0.6 ** h * 4, 3) for h in (1, 2, 3)],[12.4, 11.44, 10.864])
check("AR(1) variance with shock variance 1", r(1 / (1 - PHI ** 2), 4),1.5625)
check("MA(1) variance", 1 + THETA ** 2,1.25)
check("ARMA(1,1) lag 1 autocorrelation", r((1 + PHI * THETA) * (PHI + THETA) / (1 + 2 * PHI * THETA + THETA ** 2), 4),0.773)
check("AR(1) is stable only if |phi| < 1: 1.1^10", r(1.1 ** 10, 3),2.594)
from statsmodels.tsa.arima.model import ARIMA
rng = np.random.default_rng(1)
e = rng.normal(size=3000)
y = [0.0]
for t in range(1, 3000):
    y.append(PHI * y[-1] + e[t] + THETA * e[t - 1])
m = ARIMA(np.array(y), order=(1, 0, 1), trend="n").fit()
check("statsmodels recovers phi and theta from 3000 values", [r(m.params[0], 2), r(m.params[1], 2)],[0.6, 0.51])
check("check yourself", [0.6 * 2 + 1, 1 + 0.5 * 2],[2.2, 2])

finish()
