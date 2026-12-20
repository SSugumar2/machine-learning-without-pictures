# Checks every number in 06-regression-models/02-multiple-linear-regression.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


KM, WAIT = [1, 3, 1, 3, 2], [0, 0, 10, 10, 5]
FARE = [48, 72, 62, 98, 70]
X = [[1, a, b] for a, b in zip(KM, WAIT)]      # the 1 is for the starting fare


def predict(row, w):
    return sum(a * b for a, b in zip(row, w))


def fit(X, y):
    """Normal equation: (X transposed times X) w = X transposed times y."""
    k = len(X[0])
    XtX = [[sum(row[i] * row[j] for row in X) for j in range(k)] for i in range(k)]
    Xty = [sum(row[i] * v for row, v in zip(X, y)) for i in range(k)]
    return solve(XtX, Xty)


def gradient(X, y, w):
    n = len(X)
    errors = [predict(row, w) - v for row, v in zip(X, y)]
    return [2 * sum(e * row[j] for e, row in zip(errors, X)) / n for j in range(len(w))]


w = fit(X, FARE)
P = [predict(row, w) for row in X]
check("weights", [r(v) for v in w],[30, 15, 2])
check("predictions, errors", [[r(p) for p in P], [r(p - y) for p, y in zip(P, FARE)]],[45, 75, 65, 95, 70, -3, 3, 3, -3, 0])
check("cost", r(sum((p - y) ** 2 for p, y in zip(P, FARE)) / 5),7.2)
check("table XtX", [[sum(row[i] * row[j] for row in X) for j in range(3)] for i in range(3)],[5, 10, 25, 10, 24, 50, 25, 50, 225])
check("list Xty", [sum(row[i] * v for row, v in zip(X, FARE)) for i in range(3)],[350, 760, 1950])
f = lambda a, b: 30 + 15 * a + 2 * b
check("surface at four corners", [f(0, 0), f(4, 0), f(0, 10), f(4, 10)],[30, 90, 50, 110])
check("waiting 0, km 0 to 4", [f(a, 0) for a in range(5)],[30, 45, 60, 75, 90])
check("waiting 10, km 0 to 4", [f(a, 10) for a in range(5)],[50, 65, 80, 95, 110])
check("km 2, waiting 0, 5, 10", [f(2, b) for b in (0, 5, 10)],[60, 70, 80])
check("by hand", [(760 - 10 * 70) / (24 - 20), (1950 - 25 * 70) / (225 - 125), 350 / 5 - 15 * 2 - 2 * 5],[15, 2, 30])
check("gradient at zero", [r(v) for v in gradient(X, FARE, [0, 0, 0])],[-140, -304, -780])
check("gradient at the best weights", [r(v) for v in gradient(X, FARE, w)],[0, 0, 0])
mean = sum(FARE) / 5
r2 = 1 - 36 / sum((y - mean) ** 2 for y in FARE)
check("r squared, adjusted", [sum((y - mean) ** 2 for y in FARE), r(r2), r(1 - (1 - r2) * 4 / 2)],[1336, 0.973, 0.946])
km2, wait2 = [1, 2, 3, 4], [2, 4, 9, 11]
fare2 = [f(a, b) for a, b in zip(km2, wait2)]
check("linked inputs: fares", fare2,[49, 68, 93, 112])
check("km alone", [r(v, 2) for v in fit([[1, a] for a in km2], fare2)],[27, 21.4])
check("waiting on km", [r(v, 2) for v in fit([[1, a] for a in km2], wait2)],[-1.5, 3.2])
check("both", [r(v) for v in fit([[1, a, b] for a, b in zip(km2, wait2)], fare2)],[30, 15, 2])
check("where the credit goes", 15 + 2 * 3.2,21.4)
from sklearn.linear_model import LinearRegression
s = LinearRegression().fit([row[1:] for row in X], FARE)
check("same as scikit-learn", [r(s.intercept_), [r(v) for v in s.coef_]],[30, 15, 2])
check("check yourself", [f(2, 10), 30 + 15 * 1 + 2 * 3],[80, 51])

finish()
