# Checks every number in 06-regression-models/03-checking-a-linear-regression.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


def line(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    m = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return m, my - m * mx


def residuals(xs, ys):
    m, c = line(xs, ys)
    return [y - (m * x + c) for x, y in zip(xs, ys)]


def leverage(xs):
    n = len(xs)
    mean = sum(xs) / n
    spread = sum((x - mean) ** 2 for x in xs)
    return [1 / n + (x - mean) ** 2 / spread for x in xs]


def cooks_distance(xs, ys):
    res, lev = residuals(xs, ys), leverage(xs)
    s2 = sum(e * e for e in res) / (len(xs) - 2)
    return [e * e * h / (2 * s2 * (1 - h) ** 2) for e, h in zip(res, lev)]


def slope_report(xs, ys):
    """Slope, its standard error, and t."""
    n = len(xs)
    m, _ = line(xs, ys)
    s2 = sum(e * e for e in residuals(xs, ys)) / (n - 2)
    mean = sum(xs) / n
    error = math.sqrt(s2 / sum((x - mean) ** 2 for x in xs))
    return m, error, m / error


def vif(r_squared):
    return 1 / (1 - r_squared)


X5, Y5 = [1, 2, 3, 4, 5], [1, 4, 9, 16, 25]
check("line through a curve", line(X5, Y5),[6, -7])
check("leftovers", residuals(X5, Y5),[2, -1, -2, -1, 2])
res = residuals(X5, Y5)
check("r squared", r(1 - sum(e * e for e in res) / sum((y - 11) ** 2 for y in Y5)),0.963)
check("durbin-watson", [sum((b - a) ** 2 for a, b in zip(res, res[1:])), sum(e * e for e in res), r(20 / 14, 2)],[20, 14, 1.43])
X, Y = [1, 2, 3, 4, 10], [2, 4, 5, 8, 12]
check("leverage", [[r(h, 2) for h in leverage(X)], r(sum(leverage(X)))],[0.38, 0.28, 0.22, 0.2, 0.92, 2])
check("line with and without the last", [[r(v) for v in line(X, Y)], [r(v) for v in line(X[:4], Y[:4])]],[1.06, 1.96, 1.9, 0])
check("leftovers with far point", [r(e, 2) for e in residuals(X, Y)],[-1.02, -0.08, -0.14, 1.8, -0.56])
check("leftover of the last from the other four", r(12 - (line(X[:4], Y[:4])[0] * 10 + line(X[:4], Y[:4])[1]), 2),-7)
check("cook", [r(d, 2) for d in cooks_distance(X, Y)],[0.33, 0, 0, 0.33, 14.64])
check("vif", [r(vif(v), 2) for v in (0, 0.5, 0.8, 0.9, 0.99)],[1, 2, 5, 10, 100])
KM, FARE = [1, 2, 3, 4], [40, 70, 70, 90]
check("slope report", [r(v) for v in slope_report(KM, FARE)],[15, 3.873, 3.873])
from scipy import stats
m, e, t = slope_report(KM, FARE)
check("p value and range", [r(2 * stats.t.sf(t, 2)), r(stats.t.ppf(0.975, 2), 2), r(m - stats.t.ppf(0.975, 2) * e, 1), r(m + stats.t.ppf(0.975, 2) * e, 1)],[0.061, 4.3, -1.7, 31.7])
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import OLSInfluence
fit = sm.OLS(Y, sm.add_constant(X)).fit()
check("cook, statsmodels", [r(v, 2) for v in OLSInfluence(fit).cooks_distance[0]],[0.33, 0, 0, 0.33, 14.64])
fit = sm.OLS(FARE, sm.add_constant(KM)).fit()
check("slope report, statsmodels", [r(fit.params[1]), r(fit.bse[1]), r(fit.tvalues[1]), r(fit.pvalues[1])],[15, 3.873, 3.873, 0.061])
check("check yourself", [r(vif(0.75), 2)],4)

finish()
