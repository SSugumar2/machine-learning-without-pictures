# Checks every number in 06-regression-models/04-polynomial-regression.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


X = [0, 1, 2, 3, 4, 5]
Y = [8, 3, 4, 3, 8, 11]


def powers(x, degree):
    return [x ** k for k in range(degree + 1)]


def fit(xs, ys, degree):
    rows = [powers(x, degree) for x in xs]
    k = degree + 1
    XtX = [[sum(row[i] * row[j] for row in rows) for j in range(k)] for i in range(k)]
    Xty = [sum(row[i] * y for row, y in zip(rows, ys)) for i in range(k)]
    return solve(XtX, Xty)


def predict(x, w):
    return sum(a * b for a, b in zip(powers(x, len(w) - 1), w))


def cost(xs, ys, w):
    return sum((predict(x, w) - y) ** 2 for x, y in zip(xs, ys)) / len(xs)


W = {d: fit(X, Y, d) for d in (1, 2, 5)}
check("weights, degree 1 and 2", [[r(v) for v in W[1]], [r(v) for v in W[2]]],[4.095, 0.829, 7.429, -4.171, 1])
check("degree 5 weights", [r(v, 2) for v in W[5]],[8, -21.07, 27.67, -14.67, 3.33, -0.27])
check("curve of degree 2", [r(predict(x, W[2]), 2) for x in X],[7.43, 4.26, 3.09, 3.91, 6.74, 11.57])
check("training costs", [r(cost(X, Y, W[d]), 2) for d in (1, 2, 5)],[7.14, 0.91, 0])
NEWX, NEWY = [0.5, 2.5, 4.5, 6], [5, 3.5, 9, 19]
check("new data costs", [r(cost(NEWX, NEWY, W[d]), 2) for d in (1, 2, 5)],[26.85, 0.2, 995.42])
check("predictions at 6", [r(predict(6, W[d]), 1) for d in (1, 2, 5)],[9.1, 18.4, -44])
check("predictions at 0.5", [r(predict(0.5, W[d]), 2) for d in (1, 2, 5)],[4.51, 5.59, 2.75])
b = W[2]
check("bottom", [r(-b[1] / (2 * b[2]), 2), r(predict(-b[1] / (2 * b[2]), b), 2)],[2.09, 3.08])
check("slope of degree 2 at 0, 2, 4", [r(b[1] + 2 * b[2] * x, 2) for x in (0, 2, 4)],[-4.17, -0.17, 3.83])
check("columns for x 3", powers(3, 3),[1, 3, 9, 27])
check("columns for two inputs, degree 2", [1, 2, 3, 2 * 2, 2 * 3, 3 * 3],[1, 2, 3, 4, 6, 9])
check("large powers", 50 ** 5,312500000)
import numpy as np
check("same as numpy", [r(v) for v in np.polyfit(X, Y, 2)[::-1]],[7.429, -4.171, 1])
check("check yourself", [powers(2, 3)],[1, 2, 4, 8])

finish()
