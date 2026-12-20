# Checks every number in 22-explaining-models-automl-and-graph-networks/02-lime.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
from sklearn.linear_model import Ridge


def black_box(X):
    return np.sin(X[:, 0]) + X[:, 1] ** 2


x0 = np.array([1.0, 1.0])
check("black box at (1, 1)", r(float(black_box(x0[None])[0]), 4),1.8415)
check("true slopes there: cos 1, and 2", [r(math.cos(1), 4), 2.0],[0.5403, 2])
rng = np.random.default_rng(0)
Z = x0 + rng.normal(0, 0.3, (500, 2))
yz = black_box(Z)
d2 = ((Z - x0) ** 2).sum(1)
w = np.exp(-d2 / 0.25 ** 2)
check("weights of the first three samples", [r(v, 3) for v in w[:3]],[0.953, 0.545, 0.548])
check("distances of the first three", [r(math.sqrt(v), 3) for v in d2[:3]],[0.055, 0.195, 0.194])
A = np.column_stack([np.ones(len(Z)), Z - x0])
W = np.diag(w)
beta = np.linalg.solve(A.T @ W @ A, A.T @ W @ yz)
check("weighted line: value at (1, 1) and two slopes", [r(v, 3) for v in beta],[1.853, 0.532, 1.993])
sk = Ridge(alpha=1e-8).fit(Z - x0, yz, sample_weight=w)
check("same from scikit-learn with sample weights", [r(sk.intercept_, 3)] + [r(v, 3) for v in sk.coef_],[1.853, 0.532, 1.993])
wide = np.exp(-d2 / 3.0 ** 2)
bw = np.linalg.solve(A.T @ np.diag(wide) @ A, A.T @ np.diag(wide) @ yz)
check("with a very wide kernel (3): slopes", [r(v, 3) for v in bw[1:]],[0.543, 2.008])
far = x0 + rng.normal(0, 2.0, (500, 2))
Af = np.column_stack([np.ones(500), far - x0])
bf = np.linalg.lstsq(Af, black_box(far), rcond=None)[0]
check("samples spread widely and unweighted: slopes", [r(v, 3) for v in bf[1:]],[0.107, 1.864])
check("check yourself", [r(math.exp(-0.25 ** 2 / 0.25 ** 2), 3), r(math.exp(-0.5 ** 2 / 0.25 ** 2), 4)],[0.368, 0.0183])

finish()
