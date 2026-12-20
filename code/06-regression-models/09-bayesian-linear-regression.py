# Checks every number in 06-regression-models/09-bayesian-linear-regression.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


X, Y = [-1.5, -0.5, 0.5, 1.5], [-27.5, 2.5, 2.5, 22.5]     # distances and fares, centred
NOISE = 75.0                                              # variance of one ride around the line


def update(mean, variance, x, y, noise):
    """One ride changes the belief about the slope."""
    sure_before = 1 / variance
    sure_ride = x * x / noise
    sure_after = sure_before + sure_ride
    new_mean = (sure_before * mean + sure_ride * (y / x)) / sure_after
    return new_mean, 1 / sure_after


def posterior(mean, variance, xs, ys, noise):
    for x, y in zip(xs, ys):
        mean, variance = update(mean, variance, x, y, noise)
    return mean, variance


m, v, rows = 10.0, 25.0, []
for x, y in zip(X, Y):
    m, v = update(m, v, x, y, NOISE)
    rows.append([r(y / x, 2), r(m, 2), r(math.sqrt(v), 2)])
check("ride by ride: own slope, mean, spread", rows,[18.33, 13.57, 3.78, -5, 12.73, 3.69, 5, 12.39, 3.61, 15, 13.12, 3.06])
check("all at once", [r(1 / 25 * 10 + 5 / 75 * 15, 4), r(1 / 25 + 5 / 75, 4), r((0.4 + 1) / (0.04 + 5 / 75), 3)],[1.4, 0.1067, 13.125])
check("final", [r(m), r(v), r(math.sqrt(v), 2)],[13.125, 9.375, 3.06])
check("95 percent range", [r(m - 1.96 * math.sqrt(v), 1), r(m + 1.96 * math.sqrt(v), 1)],[7.1, 19.1])
check("order does not matter", [r(a) for a in posterior(10.0, 25.0, X[::-1], Y[::-1], NOISE)],[13.125, 9.375])
check("strong and weak beliefs", [[r(a, 2) for a in posterior(10.0, s, X, Y, NOISE)] for s in (1.0, 25.0, 10000.0)],[10.31, 0.94, 13.12, 9.38, 14.99, 14.98])
check("ridge link", [75 / 25, r(posterior(0.0, 25.0, X, Y, NOISE)[0]), 75 / (5 + 3)],[3, 9.375, 9.375])
at = lambda d: [r(67.5 + d * m, 2), r(math.sqrt(d * d * v), 2), r(math.sqrt(d * d * v + NOISE), 2)]
check("prediction at 2.5, 4 and 10 km", [at(0), at(1.5), at(7.5)],[67.5, 0, 8.66, 87.19, 4.59, 9.8, 165.94, 22.96, 24.54])
check("ten times the data", [r(a, 2) for a in posterior(10.0, 25.0, X * 10, Y * 10, NOISE)],[14.72, 1.42])
check("check yourself", [(4 * 10 + 1 * 20) / 5],12)

finish()
