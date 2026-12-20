# Checks every number in 09-clustering-reduction-and-patterns/13-anomaly-detection.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
X = [10, 11, 12, 13, 14, 40]


def c(n):
    harmonic = math.log(n - 1) + 0.5772156649
    return 2 * harmonic - 2 * (n - 1) / n


check("average path length c(n) for n 6 and 256", [r(c(6)), r(c(256))],[2.707, 10.245])
check("chance one random cut isolates 40", r((40 - 14) / (40 - 10)),0.867)
check("score for path lengths 1, c(6), 4 with n 6", [r(2 ** (-1 / c(6))), r(2 ** (-c(6) / c(6))), r(2 ** (-4 / c(6)))],[0.774, 0.5, 0.359])
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
A = np.array(X, float).reshape(-1, 1)
iso = IsolationForest(n_estimators=500, random_state=0).fit(A)
check("isolation forest scores (higher means stranger)", [r(-v, 2) for v in iso.score_samples(A)],[0.48, 0.4, 0.38, 0.39, 0.45, 0.75])
check("isolation forest flags", list(iso.predict(A)),[1, 1, 1, 1, 1, -1])


def knn(p, k=2):
    return sorted((abs(p - q), q) for q in X if q != p)[:k]


def kdist(p, k=2):
    return knn(p, k)[-1][0]


def lrd(p, k=2):
    reach = [max(kdist(q, k), d) for d, q in knn(p, k)]
    return 1 / (sum(reach) / k)


def lof(p, k=2):
    return sum(lrd(q, k) for d, q in knn(p, k)) / k / lrd(p, k)


check("2nd nearest distance of each point", [kdist(p) for p in X],[2, 1, 1, 1, 2, 27])
check("neighbours of 40", [q for d, q in knn(40)],[14, 13])
check("reach distances from 40", [max(kdist(q), d) for d, q in knn(40)],[26, 27])
check("local density of each point", [r(lrd(p)) for p in X],[0.667, 0.667, 1, 0.667, 0.667, 0.038])
check("LOF of each point", [r(lof(p)) for p in X],[1.25, 1.25, 0.667, 1.25, 1.25, 17.667])
lo = LocalOutlierFactor(n_neighbors=2).fit(A)
check("same as scikit-learn", [r(-v) for v in lo.negative_outlier_factor_],[1.25, 1.25, 0.667, 1.25, 1.25, 17.667])
# one-class svm learns the normal days only, then judges new values
oc = OneClassSVM(nu=0.2, gamma=0.05).fit(A[:5])
check("one-class svm on the normal values: all inside", list(oc.predict(A[:5])),[1, 1, 1, 1, 1])
check("new values 12, 15, 17, 40: flags", list(oc.predict([[12], [15], [17], [40]])),[1, -1, -1, -1])
check("new values: rule values", [r(v) for v in oc.decision_function([[12], [15], [17], [40]])],[0.094, -0.106, -0.363, -0.725])
check("check yourself", [r(2 ** (-1)), r(1.0, 1)],[0.5, 1])

finish()
