# Checks every number in 12-time-series-and-survival/03-exponential-smoothing.md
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



def ses(y, a):
    level = y[0]
    out = []
    for v in y:
        out.append(level)
        level = a * v + (1 - a) * level
    return out, level


fit5, last5 = ses(Y[:12], 0.5)
check("simple smoothing, alpha 0.5: one-step guesses for quarters 1 to 6", [r(v, 2) for v in fit5[:6]],[117, 117, 110.5, 105.25, 118.12, 125.56])
check("forecast after 12 quarters, alpha 0.5 and 0.1", [r(last5, 2), r(ses(Y[:12], 0.1)[1], 2)],[156.87, 132.51])
check("weights on the last 4 values, alpha 0.5", [0.5 * 0.5 ** k for k in range(4)],[0.5, 0.25, 0.125, 0.0625])


def holt(y, a, b):
    level, trend = y[0], y[1] - y[0]
    for v in y[1:]:
        prev = level
        level = a * v + (1 - a) * (level + trend)
        trend = b * (level - prev) + (1 - b) * trend
    return level, trend


lv, tr = holt(Y[:12], 0.5, 0.3)
check("holt after 12 quarters: level, trend", [r(lv, 2), r(tr, 2)],[160.85, 6.23])
check("holt forecasts for quarters 13 to 16", [r(lv + h * tr, 2) for h in range(1, 5)],[167.08, 173.3, 179.53, 185.75])


def holt_winters(y, a, b, g, m=4):
    level = sum(y[:m]) / m
    trend = (sum(y[m:2 * m]) - sum(y[:m])) / m / m
    season = [v - level for v in y[:m]]
    for t in range(m, len(y)):
        s = season[t % m]
        prev = level
        level = a * (y[t] - s) + (1 - a) * (level + trend)
        trend = b * (level - prev) + (1 - b) * trend
        season[t % m] = g * (y[t] - level) + (1 - g) * s
    return level, trend, season


L, B, S = holt_winters(Y[:12], 0.5, 0.3, 0.3)
check("holt-winters start: level, trend, seasons", [r(sum(Y[:4]) / 4, 2), r((sum(Y[4:8]) - sum(Y[:4])) / 16, 3), [r(v - sum(Y[:4]) / 4, 2) for v in Y[:4]]],[113, 4.75, 4, -9, -13, 18])
check("holt-winters after 12: level, trend", [r(L, 2), r(B, 3)],[158.05, 4.414])
check("holt-winters after 12: seasons", [r(v, 2) for v in S],[7.05, -7.98, -14.97, 15.57])
hw = [L + h * B + S[(12 + h - 1) % 4] for h in range(1, 5)]
check("holt-winters forecasts 13 to 16", [r(v, 2) for v in hw],[169.51, 158.89, 156.32, 191.28])
check("actual 13 to 16", Y[12:],[175, 166, 159, 190])
check("mae of holt and holt-winters", [r(sum(abs(lv + h * tr - y) for h, y in zip(range(1, 5), Y[12:])) / 4, 2), r(sum(abs(f - y) for f, y in zip(hw, Y[12:])) / 4, 2)],[10, 4.14])
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
import numpy as np
s = SimpleExpSmoothing(np.array(Y[:12], float), initialization_method="known", initial_level=Y[0]).fit(smoothing_level=0.5, optimized=False)
check("same as statsmodels: simple smoothing forecast", r(s.forecast(1)[0], 2),156.87)
check("check yourself", [0.2 * 50 + 0.8 * 40, 0.2 * 0.8 ** 2],[42, 0.128])

finish()
