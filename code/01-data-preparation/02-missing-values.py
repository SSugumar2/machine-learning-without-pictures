# Checks every number in 01-data-preparation/02-missing-values.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


AGE = [25, None, 31, 40, None, 22, 31]
INCOME = [30, 52, 41, 60, 28, 26, 45]       # in thousands, never missing


def known(values):
    return [v for v in values if v is not None]


def fill(values, filler):
    return [filler if v is None else v for v in values]


def mean(v):
    return sum(v) / len(v)


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def mode(v):
    return max(sorted(set(v)), key=v.count)


def variance(v):
    m = mean(v)
    return sum((a - m) ** 2 for a in v) / len(v)


def knn_fill(values, helper, k):
    out = list(values)
    for i, v in enumerate(values):
        if v is None:
            near = sorted((abs(helper[i] - helper[j]), j) for j, u in enumerate(values) if u is not None)[:k]
            out[i] = mean([values[j] for _, j in near])
    return out


K = known(AGE)
check("known ages", [len(K), mean(K), median(K), mode(K)],[5, 29.8, 31, 31])
check("filled with mean", fill(AGE, mean(K)),[25, 29.8, 31, 40, 29.8, 22, 31])
check("variance before and after", [r(variance(K), 2), r(variance(fill(AGE, mean(K))), 2)],[38.16, 27.26])
check("filled with median, mode", [fill(AGE, median(K)), fill(AGE, mode(K))],[25, 31, 31, 40, 31, 22, 31, 25, 31, 31, 40, 31, 22, 31])
check("indicator column", [1 if v is None else 0 for v in AGE],[0, 1, 0, 0, 1, 0, 0])
check("knn neighbours by income, k 2", [knn_fill(AGE, INCOME, 2)[1], knn_fill(AGE, INCOME, 2)[4]],[35.5, 23.5])
check("income distances for row 2", sorted(abs(52 - INCOME[j]) for j in (0, 2, 3, 5, 6)),[7, 8, 11, 22, 26])
check("income distances for row 5", sorted(abs(28 - INCOME[j]) for j in (0, 2, 3, 5, 6)),[2, 2, 13, 17, 32])
check("delete rows instead", [len(K), r(1 - 5 / 7, 3)],[5, 0.286])
check("rows left with 10 columns, 5 percent missing each", r(0.95 ** 10, 3),0.599)
import numpy as np
from sklearn.impute import KNNImputer, SimpleImputer
col = np.array([[np.nan if v is None else v] for v in AGE])
check("same as scikit-learn", [SimpleImputer(strategy="mean").fit_transform(col)[1][0], SimpleImputer(strategy="median").fit_transform(col)[1][0]],[29.8, 31])
both = np.array([[np.nan if a is None else a, b] for a, b in zip(AGE, INCOME)], float)
check("knn, scikit-learn on raw columns", [KNNImputer(n_neighbors=2).fit_transform(both)[i][0] for i in (1, 4)],[35.5, 23.5])
check("check yourself", [mean([10, 20, 60]), median([10, 20, 60])],[30, 20])

finish()
