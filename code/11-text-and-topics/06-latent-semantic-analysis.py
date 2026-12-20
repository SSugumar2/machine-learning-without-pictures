# Checks every number in 11-text-and-topics/06-latent-semantic-analysis.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
DOCS = ["car engine road", "automobile engine road", "car automobile", "garden flower rain", "garden rain soil"]
TERMS = sorted({w for d in DOCS for w in d.split()})
A = np.array([[d.split().count(t) for d in DOCS] for t in TERMS], float)
check("terms", TERMS,['automobile', 'car', 'engine', 'flower', 'garden', 'rain', 'road', 'soil'])
check("table size: terms by documents", list(A.shape),[8, 5])
U, S, Vt = np.linalg.svd(A, full_matrices=False)
check("singular values", [r(v) for v in S],[2.358, 2.236, 1.199, 1, 1])
k = 2
docs2 = (np.diag(S[:k]) @ Vt[:k]).T


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


check("documents in 2 concepts (size of each part)", [[r(abs(v), 2) for v in d] for d in docs2],[1.55, 0, 1.55, 0, 0.87, 0, 0, 1.58, 0, 1.58])
check("raw cosine: doc 1-2, 1-3, 1-4", [r(cos(A[:, 0], A[:, 1])), r(cos(A[:, 0], A[:, 2])), r(cos(A[:, 0], A[:, 3]))],[0.667, 0.408, 0])
check("concept cosine: doc 1-2, 1-3, 1-4", [r(cos(docs2[0], docs2[1])), r(cos(docs2[0], docs2[2])), r(cos(docs2[0], docs2[3]))],[1, 1, 0])
q = np.array([1.0 if t == "automobile" else 0.0 for t in TERMS])
q2 = np.diag(1 / S[:k]) @ U[:, :k].T @ q
check("query automobile: raw cosine with doc 1", r(cos(q, A[:, 0])),0)
check("query automobile: concept cosine with each doc", [r(cos(q2, Vt[:k, j])) for j in range(5)],[1, 1, 1, 0, 0])
check("share of sum of squares kept by 2 concepts", r((S[:2] ** 2).sum() / (S ** 2).sum()),0.754)
from sklearn.decomposition import TruncatedSVD
t = TruncatedSVD(2, random_state=0).fit(A.T)
check("same singular values as scikit-learn", [r(v) for v in t.singular_values_],[2.358, 2.236])
check("check yourself", [r(3 ** 2 / (3 ** 2 + 1 ** 2), 2)],0.9)

finish()
