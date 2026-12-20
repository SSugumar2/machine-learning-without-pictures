# Checks every number in 12-time-series-and-survival/08-arima-family.md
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
import warnings
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
warnings.filterwarnings("ignore")
train = np.array(Y[:12], float)
test = np.array(Y[12:], float)
mae = lambda f: float(np.mean(np.abs(f - test)))
m1 = ARIMA(train, order=(0, 1, 1)).fit()
check("ARIMA(0,1,1): theta, forecasts", [r(m1.params[0], 2)] + [r(v, 1) for v in m1.forecast(4)],[-0.39, 160, 160, 160, 160])
check("its mae", r(mae(m1.forecast(4)), 2),13)
m2 = SARIMAX(train, order=(0, 0, 0), seasonal_order=(0, 1, 0, 4), trend="c").fit(disp=False)
check("SARIMA(0,0,0)(0,1,0,4) with constant: forecasts", [r(v, 2) for v in m2.forecast(4)],[175.88, 164.88, 157.88, 191.88])
check("its mae", r(mae(m2.forecast(4)), 2),1.25)
check("by hand: last year plus average yearly growth", [y_ + (sum(Y[8:12]) - sum(Y[:4])) / 8 for y_ in Y[8:12]],[175.875, 164.875, 157.875, 191.875])
grid = {}
for p in (0, 1):
    for q in (0, 1):
        try:
            grid[(p, q)] = SARIMAX(train, order=(p, 0, q), seasonal_order=(0, 1, 0, 4), trend="c").fit(disp=False).aic
        except Exception:
            pass
best = min(grid, key=grid.get)
check("aic for (p, q) 00, 01, 10, 11", [r(grid[k], 1) for k in sorted(grid)],[40.8, 37.1, 39.5, 44.4])
check("best (p, q) by aic", list(best),[0, 1])
# forecasting on residuals: trend line + AR(1) on what is left
t = np.arange(1, 13, dtype=float)
D = np.array([[1.0 if (k - 1) % 4 == q else 0.0 for q in range(1, 4)] for k in range(1, 17)])
X = np.column_stack([np.ones(12), t, D[:12]])
b, *_ = np.linalg.lstsq(X, train, rcond=None)
res = train - X @ b
phi = float(res[1:] @ res[:-1] / (res[:-1] @ res[:-1]))
check("residual AR(1) phi", r(phi, 3),-0.548)
check("last residual", r(res[-1], 3),1.458)
Xf = np.column_stack([np.ones(4), np.arange(13, 17, dtype=float), D[12:]])
f = Xf @ b + np.array([res[-1] * phi ** h for h in range(1, 5)])
check("regression + AR(1) residual forecasts", [r(v, 2) for v in f],[174.28, 165.19, 158.84, 190.55])
check("its mae", r(mae(f), 2),0.56)
check("check yourself", [100 + 1 * (100 - 90), 100 + 0.5 * 10],[110, 105])

finish()
