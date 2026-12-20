# Checks every number in 01-data-preparation/08-choosing-features.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


X1 = [1, 2, 3, 4, 5, 6]
X2 = [2, 1, 4, 3, 6, 5]
X3 = [1.1, 2.0, 2.9, 4.2, 4.9, 6.1]        # almost a copy of X1
X4 = [5, 5, 5, 5, 5, 5]                    # never changes
Y = [5, 6, 11, 12, 17, 18]
COLS = {"x1": X1, "x2": X2, "x3": X3, "x4": X4}


def corr(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    top = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return top / (sa * sb) if sa and sb else 0.0


def leftover(names):
    """Squared errors of a linear regression on these columns."""
    rows = [[1] + [COLS[k][i] for k in names] for i in range(len(Y))]
    k = len(rows[0])
    w = solve([[sum(a[i] * a[j] for a in rows) for j in range(k)] for i in range(k)], [sum(a[i] * y for a, y in zip(rows, Y)) for i in range(k)])
    return sum((sum(a * b for a, b in zip(row, w)) - y) ** 2 for row, y in zip(rows, Y))


def forward(names, steps):
    chosen, path = [], []
    for _ in range(steps):
        best = min((k for k in names if k not in chosen), key=lambda k: leftover(chosen + [k]))
        chosen.append(best)
        path.append((best, round(leftover(chosen), 3)))
    return path


var = lambda v: sum((a - sum(v) / len(v)) ** 2 for a in v) / len(v)
check("variances", [r(var(v), 3) for v in (X1, X2, X3, X4)],[2.917, 2.917, 2.929, 0])
check("correlation with y", [r(corr(v, Y), 3) for v in (X1, X2, X3, X4)],[0.981, 0.922, 0.971, 0])
check("correlation x1 with x3, x1 with x2", [r(corr(X1, X3), 3), r(corr(X1, X2), 3)],[0.998, 0.829])
check("leftover with nothing", r(sum((y - 11.5) ** 2 for y in Y), 2),145.5)
check("leftover with one column", [r(leftover([k]), 3) for k in ("x1", "x2", "x3")],[5.486, 21.943, 8.314])
check("forward selection", [list(p) for p in forward(["x1", "x2", "x3"], 3)],['x1', 5.486, 'x2', 0, 'x3', 0])
R2 = [[1, a, b] for a, b in zip(X1, X2)]
check("weights with x1 and x2", [r(v, 3) for v in solve([[sum(a[i] * a[j] for a in R2) for j in range(3)] for i in range(3)], [sum(a[i] * y for a, y in zip(R2, Y)) for i in range(3)])], [1, 2, 1])
from sklearn.linear_model import Lasso
import numpy as np
Xm = np.array([X1, X2, X3]).T
check("lasso weights, alpha 0.5", [r(v, 2) for v in Lasso(alpha=0.5).fit(Xm, Y).coef_],[1.91, 0.91, 0])
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
check("recursive elimination keeps", [bool(v) for v in RFE(LinearRegression(), n_features_to_select=2).fit(Xm, Y).support_],[True, True, False])
check("check yourself", [2 ** 10, r(corr([1, 2, 3], [3, 2, 1]), 1)],[1024, -1])

finish()
