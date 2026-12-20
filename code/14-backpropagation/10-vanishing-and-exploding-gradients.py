# Checks every number in 14-backpropagation/10-vanishing-and-exploding-gradients.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
check("sigmoid slope at most 0.25: after 5, 10, 20 layers", [0.25 ** 5, r(0.25 ** 10, 9), r(0.25 ** 20, 15)],[0.0009765625, 9.54e-07, 0.0])
check("weights 0.5 and 1.5, times 20 layers", [r(0.5 ** 20, 9), r(1.5 ** 20, 1)],[9.54e-07, 3325.3])
rng = np.random.default_rng(0)


def grad_norms(kind, layers=20, n=64):
    Ws = []
    for _ in range(layers):
        std = math.sqrt(2 / n) if kind == "relu he" else math.sqrt(1 / n)
        Ws.append(rng.normal(0, std, size=(n, n)))
    x = rng.normal(size=(256, n))
    acts, pre = [x], []
    for W in Ws:
        z = acts[-1] @ W
        pre.append(z)
        if kind == "sigmoid":
            a = 1 / (1 + np.exp(-z))
        elif kind == "residual":
            a = acts[-1] + 0.1 * np.maximum(z, 0)
        else:
            a = np.maximum(z, 0)
        acts.append(a)
    g = np.ones_like(acts[-1])
    norms = []
    for W, z, a_prev in zip(reversed(Ws), reversed(pre), reversed(acts[:-1])):
        if kind == "sigmoid":
            s = 1 / (1 + np.exp(-z))
            g_in = (g * s * (1 - s)) @ W.T
        elif kind == "residual":
            g_in = g + (0.1 * g * (z > 0)) @ W.T
        else:
            g_in = (g * (z > 0)) @ W.T
        g = g_in
        norms.append(float(np.abs(g).mean()))
    return norms


s = grad_norms("sigmoid")
h = grad_norms("relu he")
res = grad_norms("residual")
check("sigmoid, Xavier: power of 10 of the average gradient size at layers 19, 10, 1", [r(math.log10(s[0]), 1), r(math.log10(s[9]), 1), r(math.log10(s[19]), 1)], [-0.7, -6.4, -12.9])
check("relu, He: the same", [r(h[0], 3), r(h[9], 3), r(h[19], 3)],[0.838, 1.316, 1.328])
check("relu with skip connections (branch scaled by 0.1): the same", [r(res[0], 3), r(res[9], 3), r(res[19], 3)],[1.023, 1.237, 1.431])
g = np.array([30.0, 40.0])
check("clipping by norm to 5", [r(v, 2) for v in g * min(1, 5 / np.linalg.norm(g))],[3, 4])
check("check yourself", [r(0.25 ** 3, 6), r(0.9 ** 50, 4)],[0.015625, 0.0052])

finish()
