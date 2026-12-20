# Checks every number in 06-regression-models/06-lasso-regression-l1.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


KM, FARE = [1, 2, 3, 4], [40, 70, 70, 90]


def soft_threshold(value, amount):
    if value > amount:
        return value - amount
    if value < -amount:
        return value + amount
    return 0.0


def lasso(X, y, strength, rounds=200):
    """Coordinate descent. X and y are centred. Cost: squares / (2n) + strength * sizes."""
    n, k = len(X), len(X[0])
    w = [0.0] * k
    for _ in range(rounds):
        for j in range(k):
            # what is left for input j when the others have had their say
            left = [v - sum(w[i] * row[i] for i in range(k) if i != j) for row, v in zip(X, y)]
            pull = sum(row[j] * e for row, e in zip(X, left)) / n
            size = sum(row[j] ** 2 for row in X) / n
            w[j] = soft_threshold(pull, strength) / size
    return w


def centre(v):
    m = sum(v) / len(v)
    return [a - m for a in v]


x1, y1 = [[v] for v in centre(KM)], centre(FARE)
check("pull and size", [75 / 4, 5 / 4],[18.75, 1.25])
S = (0, 5, 10, 15, 18.75, 25)
check("slopes", [r(lasso(x1, y1, s)[0]) for s in S],[15, 11, 7, 3, 0, 0])
check("ridge in the same form", [r(18.75 / (1.25 + s)) for s in S],[15, 3, 1.667, 1.154, 0.938, 0.714])
a, b = centre([1, 3, 1, 3, 2]), centre([0, 0, 10, 10, 5])
Z = [[u / 0.8 ** 0.5, v / 20 ** 0.5] for u, v in zip(a, b)]
y2 = centre([48, 72, 62, 98, 70])
check("spreads", [r(0.8 ** 0.5), r(20 ** 0.5)],[0.894, 4.472])
P = (0, 4, 8, 8.95, 12, 13.42, 14)
check("path, scaled inputs", [[r(v, 2) for v in lasso(Z, y2, s)] for s in P],[13.42, 8.94, 9.42, 4.94, 5.42, 0.94, 4.47, 0, 1.42, 0, 0, 0, 0, 0])
check("pulls, scaled", [r(sum(row[j] * v for row, v in zip(Z, y2)) / 5, 2) for j in (0, 1)],[13.42, 8.94])
from sklearn.linear_model import Lasso
check("same as scikit-learn", [r(Lasso(alpha=5).fit([[v] for v in KM], FARE).coef_[0])],11)
check("path, scikit-learn", [r(v, 2) for v in Lasso(alpha=4).fit(Z, y2).coef_],[9.42, 4.94])
check("check yourself", [soft_threshold(6, 2) / 2, soft_threshold(1.5, 2) / 2],[2, 0])

finish()
