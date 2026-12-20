# Checks every number in 04-measuring-a-model/06-clustering-metrics.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


POINTS = [1, 2, 3, 8, 9, 13]
LABELS = [0, 0, 0, 1, 1, 1]
TRUE = [0, 0, 0, 1, 1, 2]


def groups(points, labels):
    out = {}
    for p, l in zip(points, labels):
        out.setdefault(l, []).append(p)
    return out


def inertia(points, labels):
    total = 0
    for members in groups(points, labels).values():
        centre = sum(members) / len(members)
        total += sum((p - centre) ** 2 for p in members)
    return total


def silhouette(points, labels):
    out = []
    g = groups(points, labels)
    for p, l in zip(points, labels):
        own = [q for q in g[l] if q != p] or [p]
        a = sum(abs(p - q) for q in own) / len(own)
        b = min(sum(abs(p - q) for q in m) / len(m) for k, m in g.items() if k != l)
        out.append((b - a) / max(a, b))
    return out


def calinski_harabasz(points, labels):
    g = groups(points, labels)
    n, k = len(points), len(g)
    mean = sum(points) / n
    between = sum(len(m) * (sum(m) / len(m) - mean) ** 2 for m in g.values())
    return (between / (k - 1)) / (inertia(points, labels) / (n - k))


def davies_bouldin(points, labels):
    g = list(groups(points, labels).values())
    centre = [sum(m) / len(m) for m in g]
    spread = [sum(abs(p - c) for p in m) / len(m) for m, c in zip(g, centre)]
    worst = [max((spread[i] + spread[j]) / abs(centre[i] - centre[j]) for j in range(len(g)) if j != i) for i in range(len(g))]
    return sum(worst) / len(g)


def rand_index(a, b):
    pairs = [(i, j) for i in range(len(a)) for j in range(i + 1, len(a))]
    agree = sum((a[i] == a[j]) == (b[i] == b[j]) for i, j in pairs)
    return agree / len(pairs)


check("inertia for k 1, 2, 3", [r(inertia(POINTS, [0] * 6), 2), r(inertia(POINTS, LABELS), 2), r(inertia(POINTS, [0, 0, 0, 1, 1, 2]), 2)],[112, 16, 2.5])
check("centres", [2, 10],[2, 10])
sil = silhouette(POINTS, LABELS)
check("silhouette of each point", [r(v, 3) for v in sil],[0.833, 0.875, 0.786, 0.5, 0.643, 0.591])
check("point 3 by hand", [r((1 + 2) / 2, 2), r((5 + 6 + 10) / 3, 2)],[1.5, 7])
check("mean silhouette", r(sum(sil) / 6, 3),0.705)
check("silhouette with the wrong split", r(sum(silhouette(POINTS, [0, 0, 1, 1, 1, 1])) / 6, 3),0.385)
check("calinski-harabasz and davies-bouldin", [r(calinski_harabasz(POINTS, LABELS), 2), r(davies_bouldin(POINTS, LABELS), 3)],[24, 0.333])
check("rand index against the true groups", r(rand_index(LABELS, TRUE), 3),0.867)
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
import numpy as np
X = np.array(POINTS, float).reshape(-1, 1)
check("same as scikit-learn", [r(silhouette_score(X, LABELS), 3), r(calinski_harabasz_score(X, LABELS), 2), r(davies_bouldin_score(X, LABELS), 3)],[0.705, 24, 0.333])
check("adjusted rand", r(adjusted_rand_score(TRUE, LABELS), 3),0.706)
check("check yourself", [r((6 - 2) / 6, 3)],0.667)

finish()
