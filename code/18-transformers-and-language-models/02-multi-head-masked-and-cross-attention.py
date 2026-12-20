# Checks every number in 18-transformers-and-language-models/02-multi-head-masked-and-cross-attention.md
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



def attend(Q, K, V, mask=None):
    S = Q @ K.T / math.sqrt(Q.shape[1])
    if mask is not None:
        S = np.where(mask, S, -np.inf)
    A = softmax(S)
    return A, A @ V


# two heads, each with its own 2-number projection
WQ2 = np.array([[1, 1], [0, 0], [0, 0], [1, -1]], float)
WK2 = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], float)
WV2 = np.eye(4)[:, 2:] * 0.5
A1, O1 = attend(X @ WQ, X @ WK, X @ WV)
A2, O2 = attend(X @ WQ2, X @ WK2, X @ WV2)
check("head 1 shares of word 1", [r(v, 4) for v in A1[0]],[0.0033, 0.9411, 0.0556])
check("head 2 shares of word 1", [r(v, 4) for v in A2[0]],[0.1084, 0.4458, 0.4458])
joined = np.concatenate([O1, O2], axis=1)
check("joined output shape", list(joined.shape),[3, 4])
WO = np.eye(4)
check("after the output projection (identity here), word 1", [r(v, 4) for v in (joined @ WO)[0]],[0.9984, 0.9984, 0.2771, 0.6687])
mask = np.tril(np.ones((3, 3), bool))
Am, Om = attend(X @ WQ, X @ WK, X @ WV, mask)
check("causal mask, which words each word may see", mask.astype(int).ravel().tolist(),[1, 0, 0, 1, 1, 0, 1, 1, 1])
check("masked shares, row by row", [r(v, 4) for v in Am.ravel()],[1, 0, 0, 0.9965, 0.0035, 0, 0.0287, 0.4856, 0.4856])
ENC = np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0]])   # two encoder words
Ac, Oc = attend(X @ WQ, ENC @ WK, ENC @ WV)
check("cross-attention shares: 3 decoder words over 2 encoder words", [r(v, 4) for v in Ac.ravel()],[0.0558, 0.9442, 0.9965, 0.0035, 0.5, 0.5])
check("parameters of multi-head attention, model size 512 (Q, K, V, O with biases)", 4 * (512 * 512 + 512),1050624)
check("per head size with 8 heads", 512 // 8,64)
check("check yourself", [768 // 12, 4 * (768 * 768 + 768)],[64, 2362368])

finish()
