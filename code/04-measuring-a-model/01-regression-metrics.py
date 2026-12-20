# Checks every number in 04-measuring-a-model/01-regression-metrics.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


REAL, PRED = [10, 20, 30, 40], [12, 18, 33, 30]


def metrics(real, pred, inputs=1):
    n = len(real)
    errors = [p - y for y, p in zip(real, pred)]
    mae = sum(abs(e) for e in errors) / n
    mse = sum(e * e for e in errors) / n
    mape = 100 * sum(abs(e) / y for e, y in zip(errors, real)) / n
    mean = sum(real) / n
    total = sum((y - mean) ** 2 for y in real)
    r2 = 1 - sum(e * e for e in errors) / total
    adjusted = 1 - (1 - r2) * (n - 1) / (n - inputs - 1)
    return mae, mse, math.sqrt(mse), mape, r2, adjusted


def aic_bic(real, pred, weights):
    n = len(real)
    rss = sum((p - y) ** 2 for y, p in zip(real, pred))
    return n * math.log(rss / n) + 2 * weights, n * math.log(rss / n) + weights * math.log(n)


m = metrics(REAL, PRED)
check("mae, mse, rmse, mape", [m[0], m[1], r(m[2], 2), m[3]],[4.25, 29.25, 5.41, 16.25])
check("total spread and r squared", [sum((y - 25) ** 2 for y in REAL), r(m[4], 3)],[500, 0.766])
check("adjusted r squared", r(m[5], 3),0.649)
check("r squared of always 25, and of a bad model", [r(metrics(REAL, [25] * 4)[4], 3), r(metrics(REAL, [40, 30, 20, 10])[4], 3)],[0, -3])
check("aic, bic", [r(v, 2) for v in aic_bic(REAL, PRED, 2)],[17.5, 16.28])
KM, FARE = [1, 2, 3, 4], [40, 70, 70, 90]
lin, flat = [15 * x + 30 for x in KM], [67.5] * 4
check("rides: aic of line and of flat", [r(aic_bic(FARE, lin, 2)[0], 2), r(aic_bic(FARE, flat, 1)[0], 2)],[18.5, 25.06])
check("mape with a real value near zero", [r(100 * abs(3 - 0.5) / 0.5, 1)],500)
check("same error of 10, different scale, mape", [100 * 10 / 100, 100 * 10 / 1000],[10, 1])
from sklearn.metrics import mean_absolute_percentage_error, r2_score
check("same as scikit-learn", [r(r2_score(REAL, PRED), 3), r(100 * mean_absolute_percentage_error(REAL, PRED), 2)],[0.766, 16.25])
check("check yourself", [(1 + 1) / 2, 1 - (1 + 1) / (1 + 1)],[1, 0])

finish()
