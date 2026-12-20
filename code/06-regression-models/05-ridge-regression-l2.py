# Checks every number in 06-regression-models/05-ridge-regression-l2.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


KM, FARE = [1, 2, 3, 4], [40, 70, 70, 90]


def ridge_line(xs, ys, strength):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    top = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    bottom = sum((x - mx) ** 2 for x in xs)
    m = top / (bottom + strength)
    return m, my - m * mx


def ridge(X, y, strength):
    """Many inputs, already centred, without intercept."""
    k = len(X[0])
    table = [[sum(row[i] * row[j] for row in X) + (strength if i == j else 0) for j in range(k)] for i in range(k)]
    return solve(table, [sum(row[i] * v for row, v in zip(X, y)) for i in range(k)])


S = (0, 1, 5, 10, 100)
check("slopes", [r(ridge_line(KM, FARE, s)[0]) for s in S],[15, 12.5, 7.5, 5, 0.714])
check("intercepts", [r(ridge_line(KM, FARE, s)[1]) for s in S],[30, 36.25, 48.75, 55, 65.714])
sse = lambda m, c: sum((m * x + c - y) ** 2 for x, y in zip(KM, FARE))
def obj(m, s):
    return sse(m, 67.5 - 2.5 * m) + s * m * m
check("objective, strength 5", [[m, r(sse(m, 67.5 - 2.5 * m)), r(5 * m * m), r(obj(m, 5))] for m in (0, 5, 7.5, 10, 15)],[0, 1275, 0, 1275, 5, 650, 125, 775, 7.5, 431.25, 281.25, 712.5, 10, 275, 500, 775, 15, 150, 1125, 1275])
check("slope of the objective at 7.5", r(nudge(lambda m: obj(m, 5), 7.5)),0)
A = [[-1.5, -1.4], [-0.5, -0.6], [0.5, 0.6], [1.5, 1.4]]
y1, y2 = [-15, -4, 5, 14], [-15, -5, 6, 14]
check("twins, no penalty", [[r(v, 2) for v in ridge(A, y1, 0)], [r(v, 2) for v in ridge(A, y2, 0)]],[12, -2.5, 5, 5])
check("twins, strength 1", [[r(v, 2) for v in ridge(A, y1, 1)], [r(v, 2) for v in ridge(A, y2, 1)]],[4.62, 4.22, 4.61, 4.44])
check("correlation of the twins", r(sum(a * b for a, b in A) / math.sqrt(sum(a * a for a, _ in A) * sum(b * b for _, b in A))),0.997)
from sklearn.linear_model import Ridge
m = Ridge(alpha=5).fit([[x] for x in KM], FARE)
check("same as scikit-learn", [r(m.coef_[0]), r(m.intercept_)],[7.5, 48.75])
check("twins, scikit-learn", [r(v, 2) for v in Ridge(alpha=1, fit_intercept=False).fit(A, y1).coef_],[4.62, 4.22])
check("check yourself", [12 / (4 + 2)],2)

finish()
