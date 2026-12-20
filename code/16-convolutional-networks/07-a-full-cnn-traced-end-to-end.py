# Checks every number in 16-convolutional-networks/07-a-full-cnn-traced-end-to-end.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
rng = np.random.default_rng(0)


def conv(x, w, b):
    k = w.shape[0]
    h, wd, cin = x.shape
    out = np.zeros((h - k + 1, wd - k + 1, w.shape[3]))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            patch = x[i:i + k, j:j + k, :]
            out[i, j] = np.tensordot(patch, w, axes=([0, 1, 2], [0, 1, 2])) + b
    return np.maximum(out, 0)


def maxpool(x):
    h, w, c = x.shape
    return x[:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))


x = rng.random((28, 28, 1))
w1, b1 = rng.normal(0, 0.3, (3, 3, 1, 8)), np.zeros(8)
w2, b2 = rng.normal(0, 0.1, (3, 3, 8, 16)), np.zeros(16)
a1 = conv(x, w1, b1)
p1 = maxpool(a1)
a2 = conv(p1, w2, b2)
p2 = maxpool(a2)
flat = p2.ravel()
w3, b3 = rng.normal(0, 0.05, (flat.size, 10)), np.zeros(10)
logits = flat @ w3 + b3
check("shapes: input, conv 1, pool 1, conv 2, pool 2, flat, output", [list(x.shape), list(a1.shape), list(p1.shape), list(a2.shape), list(p2.shape), flat.size, logits.size],[28, 28, 1, 26, 26, 8, 13, 13, 8, 11, 11, 16, 5, 5, 16, 400, 10])
counts = [w1.size + b1.size, w2.size + b2.size, w3.size + b3.size]
check("parameters: conv 1, conv 2, dense", counts,[80, 1168, 4010])
check("total parameters", sum(counts),5258)
check("by formula: (3*3*1 + 1) * 8, (3*3*8 + 1) * 16, (400 + 1) * 10", [(3 * 3 * 1 + 1) * 8, (3 * 3 * 8 + 1) * 16, (400 + 1) * 10],[80, 1168, 4010])
check("dense network 784-128-10 for comparison", 784 * 128 + 128 + 128 * 10 + 10,101770)
check("multiply-adds in conv 1 and conv 2", [26 * 26 * 8 * 9, 11 * 11 * 16 * 9 * 8],[48672, 139392])

check("check yourself", [(5 * 5 * 3 + 1) * 32, 32 // 2],[2432, 16])

finish()
