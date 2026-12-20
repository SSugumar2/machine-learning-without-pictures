# Checks every number in 13-neural-network-basics/02-multi-layer-network-the-forward-pass.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np


def step(z):
    return 1 if z > 0 else 0


def xor_net(x1, x2):
    h1 = step(1 * x1 + 1 * x2 - 0.5)      # OR
    h2 = step(-1 * x1 - 1 * x2 + 1.5)     # NAND
    o = step(1 * h1 + 1 * h2 - 1.5)       # AND
    return h1, h2, o


check("XOR network: h1, h2, output for 00, 01, 10, 11", [list(xor_net(a, b)) for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]],[0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0])
W1 = np.array([[1, 1], [-1, -1]], float)
b1 = np.array([-0.5, 1.5])
W2 = np.array([[1, 1]], float)
b2 = np.array([-1.5])
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
H = (X @ W1.T + b1 > 0).astype(float)
O = (H @ W2.T + b2 > 0).astype(float)
check("matrix form: hidden for all four at once", H.ravel().tolist(),[0, 1, 1, 1, 1, 1, 1, 0])
check("matrix form: outputs", O.ravel().tolist(),[0, 1, 1, 0])
check("shapes: X, W1, H, W2, O", [list(X.shape), list(W1.shape), list(H.shape), list(W2.shape), list(O.shape)],[4, 2, 2, 2, 4, 2, 1, 2, 4, 1])


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


# a small sigmoid network with named wires
w = {"x1-h1": 0.15, "x2-h1": 0.2, "x1-h2": 0.25, "x2-h2": 0.3, "h1-o1": 0.4, "h2-o1": 0.45}
bh, bo = 0.35, 0.6
x1, x2 = 0.05, 0.1
zh1 = w["x1-h1"] * x1 + w["x2-h1"] * x2 + bh
zh2 = w["x1-h2"] * x1 + w["x2-h2"] * x2 + bh
h1, h2 = sigmoid(zh1), sigmoid(zh2)
zo = w["h1-o1"] * h1 + w["h2-o1"] * h2 + bo
check("sums into h1 and h2", [r(zh1, 4), r(zh2, 4)],[0.3775, 0.3925])
check("h1 and h2 after sigmoid", [r(h1, 4), r(h2, 4)],[0.5933, 0.5969])
check("sum into o1 and output", [r(zo, 4), r(sigmoid(zo), 4)],[1.1059, 0.7514])


def params(sizes):
    return sum(a * b + b for a, b in zip(sizes, sizes[1:]))


check("parameters: 2-2-1, 784-128-10, 784-256-128-10", [params([2, 2, 1]), params([784, 128, 10]), params([784, 256, 128, 10])],[9, 101770, 235146])
check("check yourself", [params([3, 4, 2]), list((np.zeros((5, 3)) @ np.zeros((3, 4))).shape)],[26, 5, 4])

finish()
