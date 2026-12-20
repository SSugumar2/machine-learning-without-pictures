# Checks every number in 06-regression-models/08-robust-and-quantile-regression.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


from itertools import combinations

KM = [1, 2, 3, 4, 5, 6]
FARE = [46, 59, 76, 89, 106, 220]      # the last one is a wrong entry


def weighted_line(xs, ys, w):
    total = sum(w)
    mx = sum(a * x for a, x in zip(w, xs)) / total
    my = sum(a * y for a, y in zip(w, ys)) / total
    m = sum(a * (x - mx) * (y - my) for a, x, y in zip(w, xs, ys)) / sum(a * (x - mx) ** 2 for a, x in zip(w, xs))
    return m, my - m * mx


def huber_line(xs, ys, limit, rounds=500):
    weights = [1.0] * len(xs)
    for _ in range(rounds):
        m, c = weighted_line(xs, ys, weights)
        errors = [abs(y - m * x - c) for x, y in zip(xs, ys)]
        weights = [1.0 if e <= limit else limit / e for e in errors]
    return m, c, weights


def ransac_line(xs, ys, near):
    best = []
    for i, j in combinations(range(len(xs)), 2):
        m = (ys[j] - ys[i]) / (xs[j] - xs[i])
        c = ys[i] - m * xs[i]
        friends = [k for k in range(len(xs)) if abs(ys[k] - m * xs[k] - c) <= near]
        if len(friends) > len(best):
            best = friends
    m, c = weighted_line([xs[k] for k in best], [ys[k] for k in best], [1] * len(best))
    return m, c, best


def theil_sen_slope(xs, ys):
    slopes = sorted((ys[j] - ys[i]) / (xs[j] - xs[i]) for i, j in combinations(range(len(xs)), 2))
    k = len(slopes)
    return (slopes[(k - 1) // 2] + slopes[k // 2]) / 2


def quantile_line(xs, ys, level):
    """A best quantile line passes through two of the points, so try every pair."""
    best = None
    for i, j in combinations(range(len(xs)), 2):
        if xs[i] == xs[j]:
            continue
        m = (ys[j] - ys[i]) / (xs[j] - xs[i])
        c = ys[i] - m * xs[i]
        total = sum(max(level * (y - m * x - c), (level - 1) * (y - m * x - c)) for x, y in zip(xs, ys))
        if best is None or total < best[0] - 1e-9:
            best = (total, m, c)
    return best[1], best[2]


ones = [1] * 6
check("least squares, all", [r(v, 2) for v in weighted_line(KM, FARE, ones)],[29.26, -3.07])
check("least squares, without the last", [r(v, 2) for v in weighted_line(KM[:5], FARE[:5], ones[:5])],[15, 30.2])
m, c, w = huber_line(KM, FARE, 5)
check("huber, limit 5", [r(m, 2), r(c, 2), [r(v, 3) for v in w]],[16.5, 26.7, 1, 1, 1, 1, 1, 0.053])
m, c, f = ransac_line(KM, FARE, 5)
check("ransac", [r(m, 2), r(c, 2), [k + 1 for k in f]],[15, 30.2, 1, 2, 3, 4, 5])
check("theil-sen", theil_sen_slope(KM, FARE),15.6666666667)
check("median line", [r(v, 2) for v in quantile_line(KM, FARE, 0.5)],[15, 31])
ORDERS = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]
MINUTES = [14, 15, 17, 18, 20, 24, 22, 25, 31, 26, 30, 38]
check("quantile lines 0.1, 0.5, 0.9", [[r(v, 2) for v in quantile_line(ORDERS, MINUTES, q)] for q in (0.1, 0.5, 0.9)],[4, 10, 5, 10, 7, 10])
Q = {q: quantile_line(ORDERS, MINUTES, q) for q in (0.1, 0.5, 0.9)}
check("lines at 1 and 4 km", [[r(Q[q][0] * x + Q[q][1], 1) for q in (0.1, 0.5, 0.9)] for x in (1, 4)],[14, 15, 17, 26, 30, 38])
import numpy as np
import statsmodels.api as sm
check("quantile cost as statsmodels", [bool(abs(sum(max(q * e, (q - 1) * e) for e in np.array(MINUTES) - sm.QuantReg(MINUTES, sm.add_constant(ORDERS)).fit(q=q, max_iter=5000).predict(sm.add_constant(ORDERS))) - sum(max(q * e, (q - 1) * e) for e in [y - Q[q][0] * x - Q[q][1] for x, y in zip(ORDERS, MINUTES)])) < 0.02) for q in (0.1, 0.5, 0.9)],[True, True, True])
check("check yourself", [5 / 50],0.1)

finish()
