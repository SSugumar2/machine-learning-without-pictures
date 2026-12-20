# Checks every number in 12-time-series-and-survival/01-parts-of-a-time-series.md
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


check("sales, quarter by quarter", Y,[117, 104, 100, 131, 133, 126, 120, 149, 156, 145, 138, 172, 175, 166, 159, 190])
# centred moving average over one year (2 x 4)
cma = [None, None] + [(0.5 * Y[i - 2] + Y[i - 1] + Y[i] + Y[i + 1] + 0.5 * Y[i + 2]) / 4 for i in range(2, 14)] + [None, None]
check("trend by centred moving average, quarters 3 to 14", [r(v, 2) for v in cma[2:14]],[115, 119.75, 125, 129.75, 134.88, 140.12, 144.75, 149.88, 155.12, 160.12, 165.38, 170.25])
detr = [None if c is None else y - c for y, c in zip(Y, cma)]
check("sales minus trend", [r(v, 2) for v in detr[2:14]],[-15, 11.25, 8, -3.75, -14.88, 8.88, 11.25, -4.88, -17.12, 11.88, 9.62, -4.25])
raw = [sum(detr[i] for i in range(q, 16, 4) if detr[i] is not None) / sum(detr[i] is not None for i in range(q, 16, 4)) for q in range(4)]
check("average for each quarter of the year", [r(v, 3) for v in raw],[9.625, -4.292, -15.667, 10.667])
adj = [v - sum(raw) / 4 for v in raw]
check("seasonal parts, adjusted to add to 0", [r(v, 3) for v in adj],[9.542, -4.375, -15.75, 10.583])
rem = [None if c is None else r(y - c - adj[i % 4], 2) for i, (y, c) in enumerate(zip(Y, cma))]
check("remainder, quarters 3 to 14", rem[2:14],[0.75, 0.67, -1.54, 0.62, 0.88, -1.71, 1.71, -0.5, -1.38, 1.29, 0.08, 0.12])
from statsmodels.tsa.seasonal import seasonal_decompose
import numpy as np
d = seasonal_decompose(np.array(Y, float), period=4, model="additive")
check("same as statsmodels: seasonal parts", [r(v, 3) for v in d.seasonal[:4]],[9.542, -4.375, -15.75, 10.583])
YM = [(100 + 5 * t) * (1 + SEASON[(t - 1) % 4] / 100) for t in T]
check("multiplicative series: first and last year", [r(v, 2) for v in YM[:4] + YM[12:]],[115.5, 104.5, 97.75, 132, 181.5, 161.5, 148.75, 198])
check("swing in quarter 1: first year and last year", [r(YM[0] - (100 + 5), 2), r(YM[12] - (100 + 5 * 13), 2)],[10.5, 16.5])
dm = seasonal_decompose(np.array(YM), period=4, model="multiplicative")
check("multiplicative seasonal factors", [r(v, 3) for v in dm.seasonal[:4]],[1.102, 0.952, 0.849, 1.098])
check("check yourself", [(0.5 * 10 + 20 + 30 + 40 + 0.5 * 50) / 4, 1.1 * 200],[30, 220.0])

finish()
