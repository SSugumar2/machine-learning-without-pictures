# Checks every number in 17-recurrent-networks-and-sequences/01-embedding-layers.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
VOCAB = ["<pad>", "i", "like", "tea", "coffee"]
E = np.array([[0.0, 0.0, 0.0], [0.2, -0.1, 0.5], [0.7, 0.3, -0.2], [0.1, 0.9, 0.4], [0.2, 0.8, 0.5]])
ids = [VOCAB.index(w) for w in ["i", "like", "tea"]]
check("word numbers for 'i like tea'", ids,[1, 2, 3])
check("looked up rows", E[ids].ravel().tolist(),[0.2, -0.1, 0.5, 0.7, 0.3, -0.2, 0.1, 0.9, 0.4])
onehot = np.eye(5)[ids]
check("one-hot times the table gives the same rows", (onehot @ E).ravel().tolist(),[0.2, -0.1, 0.5, 0.7, 0.3, -0.2, 0.1, 0.9, 0.4])


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


check("similarity tea-coffee, tea-like", [r(cos(E[3], E[4])), r(cos(E[3], E[2]))],[0.985, 0.334])
g = np.zeros_like(E)
grad_out = np.array([[0.1, 0.0, -0.1], [0.0, 0.2, 0.0], [0.05, 0.05, 0.05]])
for k, i in enumerate(ids):
    g[i] += grad_out[k]
E2 = E - 0.5 * g
check("rows changed by one update (rows with a gradient)", [int(i) for i in np.where(np.abs(g).sum(1) > 0)[0]],[1, 2, 3])
check("new row for 'tea'", [r(v, 3) for v in E2[3]],[0.075, 0.875, 0.375])
check("rows unchanged: pad and coffee", [E2[0].tolist(), E2[4].tolist()],[0, 0, 0, 0.2, 0.8, 0.5])
check("parameters: 50000 words, 300 numbers each", 50000 * 300,15000000)
check("check yourself", [10000 * 64, int(np.argmax(np.eye(5)[2]))],[640000, 2])

finish()
