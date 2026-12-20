# Checks every number in 13-neural-network-basics/06-starting-weights.md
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
# zeros: two hidden neurons that start equal stay equal
x = np.array([1.0, 2.0])
W = np.zeros((2, 2))
v = np.zeros(2)
h = np.tanh(W @ x)
y = v @ h
grad_v = (y - 1.0) * h
grad_W = np.outer((y - 1.0) * v * (1 - h ** 2), x)
check("zeros: hidden values, output", [h.tolist(), float(y)],[0, 0, 0])
check("zeros: gradients of v and of W", [grad_v.tolist(), grad_W.ravel().tolist()],[0, 0, 0, 0, 0, 0])
W = np.full((2, 2), 0.5)
v = np.full(2, 0.5)
h = np.tanh(W @ x)
g = np.outer(((v @ h) - 1.0) * v * (1 - h ** 2), x)
check("all 0.5: the two rows of the gradient are equal", [r(g[0, 0], 4), r(g[0, 1], 4), r(g[1, 0], 4), r(g[1, 1], 4)],[-0.0086, -0.0171, -0.0086, -0.0171])


def depth_spread(std_fn, act, layers=10, n=256):
    a = rng.normal(size=(1000, n))
    out = []
    for _ in range(layers):
        Wl = rng.normal(0, std_fn(n), size=(n, n))
        a = act(a @ Wl)
        out.append(float(a.std()))
    return out


relu = lambda z: np.maximum(z, 0)
check("spread after 1, 5, 10 tanh layers, std 1", [r(v, 2) for v in [depth_spread(lambda n: 1.0, np.tanh)[i] for i in (0, 4, 9)]],[0.97, 0.97, 0.97])
check("spread after 1, 5, 10 tanh layers, std 0.01", [r(v, 4) for v in [depth_spread(lambda n: 0.01, np.tanh)[i] for i in (0, 4, 9)]],[0.1563, 0.0001, 0])
check("spread after 1, 5, 10 tanh layers, Xavier", [r(v, 2) for v in [depth_spread(lambda n: math.sqrt(1 / n), np.tanh)[i] for i in (0, 4, 9)]],[0.63, 0.32, 0.23])
check("spread after 1, 5, 10 relu layers, Xavier", [r(v, 3) for v in [depth_spread(lambda n: math.sqrt(1 / n), relu)[i] for i in (0, 4, 9)]],[0.581, 0.143, 0.029])
check("spread after 1, 5, 10 relu layers, He", [r(v, 2) for v in [depth_spread(lambda n: math.sqrt(2 / n), relu)[i] for i in (0, 4, 9)]],[0.83, 0.75, 0.68])
a = rng.normal(size=(1000, 256))
for _ in range(10):
    a = np.tanh(a @ rng.normal(0, 1.0, size=(256, 256)))
check("tanh with std 1: share of outputs beyond 0.99, average slope 1 - a^2", [r(float((np.abs(a) > 0.99).mean()), 2), r(float((1 - a ** 2).mean()), 3)],[0.86, 0.052])
check("Xavier and He standard deviations for 256 inputs and 256 outputs", [r(math.sqrt(2 / (256 + 256)), 4), r(math.sqrt(2 / 256), 4)],[0.0625, 0.0884])
check("Xavier uniform limit for 256 in, 256 out", r(math.sqrt(6 / (256 + 256)), 4),0.1083)
Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
vec = rng.normal(size=4)
check("orthogonal: Q^T Q is the identity", [r(v_, 6) for v_ in (Q.T @ Q).ravel()],[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
check("orthogonal keeps length", [r(np.linalg.norm(vec), 4), r(np.linalg.norm(Q @ vec), 4)],[2.1, 2.1])
check("check yourself", [r(math.sqrt(2 / 100), 3), r(math.sqrt(2 / (100 + 50)), 3)],[0.141, 0.115])

finish()
