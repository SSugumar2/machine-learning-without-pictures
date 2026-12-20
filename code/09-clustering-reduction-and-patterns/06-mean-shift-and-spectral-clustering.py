# Checks every number in 09-clustering-reduction-and-patterns/06-mean-shift-and-spectral-clustering.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


X = [1, 2, 3, 7, 8, 10]
BAND = 2.5


def shift(p):
    near = [x for x in X if abs(x - p) <= BAND]
    return sum(near) / len(near)


def climb(p):
    path = [p]
    while True:
        q = shift(path[-1])
        if abs(q - path[-1]) < 1e-9:
            return path
        path.append(q)


check("path from 1", [r(v) for v in climb(1)],[1, 2])
check("path from 3", [r(v) for v in climb(3)],[3, 2])
check("path from 7", [r(v) for v in climb(7)],[7, 7.5, 8.333])
check("path from 10", [r(v) for v in climb(10)],[10, 9, 8.333])
check("peak reached by each point", [r(climb(x)[-1]) for x in X],[2, 2, 2, 8.333, 8.333, 8.333])
from sklearn.cluster import MeanShift, SpectralClustering
import numpy as np
ms = MeanShift(bandwidth=BAND).fit(np.array(X, float).reshape(-1, 1))
check("scikit-learn peaks (flat kernel)", sorted(r(v) for v in ms.cluster_centers_.ravel()),[2, 8.333])
# spectral: six people, two friend triangles joined by one weak link
A = np.zeros((6, 6))
for i, j, w in [(0, 1, 1), (0, 2, 1), (1, 2, 1), (3, 4, 1), (3, 5, 1), (4, 5, 1), (2, 3, 0.1)]:
    A[i, j] = A[j, i] = w
deg = A.sum(1)
L = np.diag(deg) - A
check("degrees", [r(v) for v in deg],[2, 2, 2.1, 2.1, 2, 2])
vals, vecs = np.linalg.eigh(L)
check("eigenvalues of the laplacian", [r(v) for v in vals],[0, 0.064, 3, 3, 3, 3.136])
f = vecs[:, 1] * np.sign(vecs[0, 1])
check("second eigenvector (fiedler), signs", [r(v) for v in f],[0.417, 0.417, 0.39, -0.39, -0.417, -0.417])
check("split by sign", [int(v > 0) for v in f],[1, 1, 1, 0, 0, 0])
check("cut weight of that split", A[:3, 3:].sum(),0.1)
check("f L f equals sum over links of w (f_i - f_j)^2", [r(f @ L @ f, 6), r(sum(A[i, j] * (f[i] - f[j]) ** 2 for i in range(6) for j in range(i + 1, 6)), 6)],[0.063771, 0.063771])
sc = SpectralClustering(2, affinity="precomputed", random_state=0).fit(A)
check("scikit-learn groups people 1-3 together and 4-6 together", [len(set(sc.labels_[:3])), len(set(sc.labels_[3:])), int(sc.labels_[0] != sc.labels_[3])],[1, 1, 1])
check("check yourself", [r((2 + 3 + 4) / 3), 3 - 1],[3, 2])

finish()
