# Checks every number in 14-backpropagation/03-backpropagation-in-matrix-form.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


X = np.array([[0.05, 0.1], [0.2, 0.4]])
T = np.array([[0.01, 0.99], [0.5, 0.5]])
W1 = np.array([[0.15, 0.25], [0.2, 0.3]])
b1 = np.array([0.35, 0.35])
W2 = np.array([[0.4, 0.5], [0.45, 0.55]])
b2 = np.array([0.6, 0.6])
N = X.shape[0]


def forward(W1, b1, W2, b2):
    H = sigmoid(X @ W1 + b1)
    O = sigmoid(H @ W2 + b2)
    return H, O, float(0.5 * ((O - T) ** 2).sum() / N)


H, O, L = forward(W1, b1, W2, b2)
check("shapes: X, W1, H, W2, O", [list(X.shape), list(W1.shape), list(H.shape), list(W2.shape), list(O.shape)],[2, 2, 2, 2, 2, 2, 2, 2, 2, 2])
check("H", [r(v, 6) for v in H.ravel()],[0.59327, 0.596884, 0.613014, 0.627148])
check("O", [r(v, 6) for v in O.ravel()],[0.751365, 0.772928, 0.755363, 0.777549])
check("average loss over the batch", r(L, 6),0.184746)
dO = (O - T) * O * (1 - O) / N
gW2 = H.T @ dO
gb2 = dO.sum(0)
dH = dO @ W2.T * H * (1 - H)
gW1 = X.T @ dH
gb1 = dH.sum(0)
check("shapes of dO, gW2, dH, gW1", [list(dO.shape), list(gW2.shape), list(dH.shape), list(gW1.shape)],[2, 2, 2, 2, 2, 2, 2, 2])
check("gW1", [r(v, 6) for v in gW1.ravel()],[0.001236, 0.001363, 0.002473, 0.002726])
check("gW2", [r(v, 6) for v in gW2.ravel()],[0.055547, 0.003413, 0.056131, 0.003684])
check("gb1, gb2", [r(v, 6) for v in list(gb1) + list(gb2)],[0.009472, 0.010547, 0.092844, 0.004954])


def num_grad(name, i, j):
    params = {"W1": W1.copy(), "W2": W2.copy()}

    def f(v):
        p = {k: a.copy() for k, a in params.items()}
        p[name][i, j] = v
        return forward(p["W1"], b1, p["W2"], b2)[2]
    return nudge(f, params[name][i, j])


check("nudge test for gW1 and gW2", [r(num_grad("W1", i, j), 6) for i in range(2) for j in range(2)] + [r(num_grad("W2", i, j), 6) for i in range(2) for j in range(2)],[0.001236, 0.001363, 0.002473, 0.002726, 0.055547, 0.003413, 0.056131, 0.003684])
# the batch gradient is the average of the single-example gradients
single = []
for n in range(N):
    Hn = sigmoid(X[n:n + 1] @ W1 + b1)
    On = sigmoid(Hn @ W2 + b2)
    single.append(Hn.T @ ((On - T[n:n + 1]) * On * (1 - On)))
check("gW2 from each example alone, top left", [r(single[0][0, 0], 6), r(single[1][0, 0], 6)],[0.082167, 0.028927])
check("their average equals the batch gradient", [r((single[0][0, 0] + single[1][0, 0]) / 2, 6), r(gW2[0, 0], 6)],[0.055547, 0.055547])
check("check yourself", [list((np.zeros((32, 10)).T @ np.zeros((32, 5))).shape)],[10, 5])

finish()
