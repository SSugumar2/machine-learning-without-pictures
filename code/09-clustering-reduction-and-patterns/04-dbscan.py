# Checks every number in 09-clustering-reduction-and-patterns/04-dbscan.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


POS = [1, 2, 3, 4, 8, 12, 13, 14, 20]
EPS, MIN = 1.5, 3


def neighbours(p):
    return [q for q in POS if abs(p - q) <= EPS]


core = [p for p in POS if len(neighbours(p)) >= MIN]
border = [p for p in POS if p not in core and any(q in core for q in neighbours(p))]
noise = [p for p in POS if p not in core and p not in border]
check("neighbour counts, itself included", [len(neighbours(p)) for p in POS],[2, 3, 3, 2, 1, 2, 3, 2, 1])
check("core points", core,[2, 3, 13])
check("border points", border,[1, 4, 12, 14])
check("noise", noise,[8, 20])
from sklearn.cluster import DBSCAN, HDBSCAN, OPTICS
import numpy as np
X = np.array(POS, float).reshape(-1, 1)
check("scikit-learn labels", list(DBSCAN(eps=EPS, min_samples=MIN).fit(X).labels_),[0, 0, 0, 0, -1, 1, 1, 1, -1])
check("with eps 4.5: labels", list(DBSCAN(eps=4.5, min_samples=MIN).fit(X).labels_),[0, 0, 0, 0, 0, 0, 0, 0, -1])
check("with min samples 4: labels", list(DBSCAN(eps=EPS, min_samples=4).fit(X).labels_),[-1, -1, -1, -1, -1, -1, -1, -1, -1])


def core_distance(p):
    return sorted(abs(p - q) for q in POS)[MIN - 1]


check("core distance of each point (3rd nearest, itself first)", [core_distance(p) for p in POS],[2, 1, 1, 2, 4, 2, 1, 2, 7])
op = OPTICS(min_samples=MIN).fit(X)
check("optics order", [POS[i] for i in op.ordering_],[1, 2, 3, 4, 8, 12, 13, 14, 20])
check("optics reachability in that order", [r(v) if np.isfinite(v) else -1 for v in op.reachability_[op.ordering_]],[-1, 2, 1, 1, 4, 4, 2, 1, 6])
check("hdbscan labels, min cluster size 3", list(HDBSCAN(min_cluster_size=3, copy=True).fit(X).labels_),[0, 0, 0, 0, 0, 1, 1, 1, -1])
check("check yourself", [len([q for q in [5, 6, 7, 10] if abs(5 - q) <= 1.5])],2)

finish()
