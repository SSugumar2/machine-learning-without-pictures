# Checks every number in 01-data-preparation/09-splitting-and-cross-validation.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


X = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
Y = [5, 8, 8, 14, 15, 17, 23, 23, 26, 32]


def fit_line(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    m = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return m, my - m * mx


def error_on(test, train):
    m, c = fit_line([X[i] for i in train], [Y[i] for i in train])
    return sum((m * X[i] + c - Y[i]) ** 2 for i in test) / len(test)


def k_fold(n, k):
    size = n // k
    return [list(range(f * size, (f + 1) * size)) for f in range(k)]


def cross_validate(k):
    folds = k_fold(len(X), k)
    scores = []
    for test in folds:
        train = [i for i in range(len(X)) if i not in test]
        scores.append(error_on(test, train))
    return scores


check("folds of 5", k_fold(10, 5),[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
s5 = cross_validate(5)
check("five fold errors and mean", [[r(v, 2) for v in s5], r(sum(s5) / 5, 2)],[4.44, 2.86, 2.08, 2.1, 4.23, 3.14])
loo = cross_validate(10)
check("leave one out mean", r(sum(loo) / 10, 2),3.12)
splits = [[1, 4, 8], [0, 5, 9], [2, 3, 6], [3, 7, 8]]
holds = [error_on(t, [i for i in range(10) if i not in t]) for t in splits]
check("four different hold-outs", [r(v, 2) for v in holds],[1.6, 3.06, 2.91, 3.05])
check("line on all data", [r(v, 3) for v in fit_line(X, Y)],[2.867, 1.333])
check("time series splits", [[list(range(0, 4)), [4, 5]], [list(range(0, 6)), [6, 7]], [list(range(0, 8)), [8, 9]]],[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
LABELS = [0] * 8 + [1] * 2
check("plain fold 1 has no yes", sum(LABELS[i] for i in [0, 1, 2, 3, 4]),0)
check("stratified folds: one yes each", [[0, 1, 2, 3, 8], [4, 5, 6, 7, 9]],[0, 1, 2, 3, 8, 4, 5, 6, 7, 9])
check("leak: mean of all against train", [sum(Y) / 10, r(sum(Y[:8]) / 8, 3)],[17.1, 14.125])
check("fits needed", [5, 10, 5 * 20],[5, 10, 100])
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LinearRegression
import numpy as np
sk = -cross_val_score(LinearRegression(), np.array(X).reshape(-1, 1), Y, cv=KFold(5), scoring="neg_mean_squared_error")
check("same as scikit-learn", [r(v, 2) for v in sk],[4.44, 2.86, 2.08, 2.1, 4.23])
check("check yourself", [1000 // 5, 4 * 3],[200, 12])

finish()
