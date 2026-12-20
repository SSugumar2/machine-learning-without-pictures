# Checks every number in 12-time-series-and-survival/02-simple-forecasts.md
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

TRAIN, TEST = Y[:12], Y[12:]


def mae(f):
    return sum(abs(a - b) for a, b in zip(f, TEST)) / len(TEST)


naive = [TRAIN[-1]] * 4
snaive = TRAIN[-4:]
ma4 = [sum(TRAIN[-4:]) / 4] * 4
drift = [TRAIN[-1] + h * (TRAIN[-1] - TRAIN[0]) / 11 for h in range(1, 5)]
check("test quarters 13 to 16", TEST,[175, 166, 159, 190])
check("naive forecast", naive,[172, 172, 172, 172])
check("seasonal naive forecast", snaive,[156, 145, 138, 172])
check("moving average of last 4", ma4,[152.75, 152.75, 152.75, 152.75])
check("drift forecast", [r(v, 2) for v in drift],[177, 182, 187, 192])
check("mae: naive, seasonal naive, moving average, drift", [r(mae(f), 2) for f in (naive, snaive, ma4, drift)],[10, 19.75, 19.75, 12])
sdrift = [TRAIN[-4 + h] + 4 * (sum(TRAIN[-4:]) - sum(TRAIN[:4])) / 4 / 8 for h in range(4)]
check("seasonal naive plus one year of growth", sdrift,[175.875, 164.875, 157.875, 191.875])
check("its mae", r(mae(sdrift), 2),1.25)
check("check yourself", [r((10 + 12 + 11) / 3, 2), 12],[11, 12])

finish()
