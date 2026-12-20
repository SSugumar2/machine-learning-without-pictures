# Checks every number in 18-transformers-and-language-models/01-self-attention.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
X = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 2.0], [1.0, 1.0, 1.0, 1.0]])   # "I", "love", "tea"
WQ = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], float)
WK = np.array([[0, 1], [1, 0], [0, 1], [1, 0]], float)
WV = np.array([[1, 0], [0, 1], [0, 1], [1, 0]], float) * 0.5


def softmax(m):
    e = np.exp(m - m.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

Q, K, V = X @ WQ, X @ WK, X @ WV
check("queries", Q.ravel().tolist(),[2, 0, 0, 4, 2, 2])
check("keys", K.ravel().tolist(),[0, 2, 4, 0, 2, 2])
check("values", V.ravel().tolist(),[0.5, 0.5, 1, 1, 1, 1])
S = Q @ K.T
check("scores Q K^T", S.ravel().tolist(),[0, 8, 4, 8, 0, 8, 4, 8, 8])
Ss = S / math.sqrt(2)
check("scaled by square root of 2", [r(v, 3) for v in Ss.ravel()],[0, 5.657, 2.828, 5.657, 0, 5.657, 2.828, 5.657, 5.657])
A = softmax(Ss)
check("attention shares, row by row", [r(v, 4) for v in A.ravel()],[0.0033, 0.9411, 0.0556, 0.4991, 0.0017, 0.4991, 0.0287, 0.4856, 0.4856])
check("each row adds to 1", [r(v, 6) for v in A.sum(1)],[1, 1, 1])
O = A @ V
check("outputs, row by row", [r(v, 4) for v in O.ravel()],[0.9984, 0.9984, 0.7504, 0.7504, 0.9856, 0.9856])
check("by hand, output of 'I', first number", r(float(A[0] @ V[:, 0]), 4),0.9984)
rng = np.random.default_rng(0)
q, k = rng.normal(size=(2000, 64)), rng.normal(size=(2000, 64))
dots = (q * k).sum(1)
check("spread of dot products for 64 numbers: plain, scaled", [r(float(dots.std()), 1), r(float((dots / 8).std()), 2)],[7.9, 0.99])
check("check yourself", [r(float(softmax(np.array([2.0, 0.0]))[0]), 3), r(4 / math.sqrt(4), 1)],[0.881, 2])

finish()
