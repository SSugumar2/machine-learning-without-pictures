# Checks every number in 16-convolutional-networks/05-transposed-convolution-and-upsampling.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
X = np.array([[1, 2], [3, 4]], float)
K = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], float)


def transposed(x, k, s):
    n = (x.shape[0] - 1) * s + k.shape[0]
    out = np.zeros((n, n))
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            out[i * s:i * s + k.shape[0], j * s:j * s + k.shape[1]] += x[i, j] * k
    return out


T = transposed(X, K, 2)
check("output size (2 - 1) * 2 + 3", T.shape[0],5)
check("transposed convolution, stride 2, rows", T.tolist(),[1, 0, 3, 0, 2, 0, 1, 0, 2, 0, 4, 0, 10, 0, 6, 0, 3, 0, 4, 0, 3, 0, 7, 0, 4])
check("centre cell gets contributions from all four inputs", T[2, 2],10)
check("nearest upsampling by 2", np.kron(X, np.ones((2, 2))).tolist(),[1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4])
# bilinear on a line: 1 and 3 to four points, corners aligned
xs = np.linspace(0, 1, 4)
check("linear upsampling of (1, 3) to 4 points", [r(1 + 2 * t, 3) for t in xs],[1, 1.667, 2.333, 3])
check("size formula with padding 1: (2 - 1) * 2 - 2 + 3", (2 - 1) * 2 - 2 * 1 + 3,3)
check("check yourself", [(4 - 1) * 2 + 2, np.kron(np.array([[5.0]]), np.ones((3, 3))).sum()],[8, 45])

finish()
