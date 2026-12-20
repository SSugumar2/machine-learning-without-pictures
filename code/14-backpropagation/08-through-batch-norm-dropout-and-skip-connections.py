# Checks every number in 14-backpropagation/08-through-batch-norm-dropout-and-skip-connections.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
# dropout
a = np.array([0.5, 1.2, -0.3, 2.0])
mask = np.array([1, 0, 1, 1])
keep = 0.75
out = a * mask / keep
g_out = np.array([0.1, 0.2, 0.3, 0.4])
check("dropout output (keep 0.75, mask 1 0 1 1)", [r(v, 4) for v in out],[0.6667, 0, -0.4, 2.6667])
check("gradient back through dropout", [r(v, 4) for v in g_out * mask / keep],[0.1333, 0, 0.4, 0.5333])
# skip connection: y = x + f(x), f(x) = 0.5 x^2
f = lambda x: 0.5 * x * x
y = lambda x: x + f(x)
check("skip: slope at x 2 = 1 + f'(2)", [r(1 + 2, 4), r(nudge(y, 2), 4)],[3, 3])
check("deep: 10 layers with slope 0.1 each, without and with skips", [r(0.1 ** 10, 12), r((1 + 0.1) ** 10, 4)],[1e-10, 2.5937])
# branches add: z = x * 3 used twice, L = z + z^2 at x 1
L = lambda x: 3 * x + (3 * x) ** 2
check("branches add: dL/dx at 1 = 3 * (1 + 2 z)", [3 * (1 + 2 * 3), r(nudge(L, 1), 4)],[21, 21])
# batch norm over a batch of 3
X = np.array([1.0, 2.0, 4.0])
G = np.array([0.5, -1.0, 2.0])
EPS = 1e-5
GAMMA, BETA = 1.5, 0.1


def bn(x):
    m = x.mean()
    v = x.var()
    return GAMMA * (x - m) / np.sqrt(v + EPS) + BETA


m, v = X.mean(), X.var()
xhat = (X - m) / np.sqrt(v + EPS)
check("batch norm: mean, variance, x hat", [r(m, 4), r(v, 4)] + [r(t, 4) for t in xhat],[2.3333, 1.5556, -1.069, -0.2673, 1.3363])
check("outputs", [r(t, 4) for t in bn(X)],[-1.5036, -0.3009, 2.1045])
gx = GAMMA / np.sqrt(v + EPS) / 3 * (3 * G - G.sum() - xhat * (G * xhat).sum())
check("gradient for each input by the formula", [r(t, 4) for t in gx],[1.0309, -1.5463, 0.5154])


def Lx(i):
    def fn(val):
        z = X.copy()
        z[i] = val
        return float((G * bn(z)).sum())
    return nudge(fn, X[i])


check("nudge test", [r(Lx(i), 4) for i in range(3)],[1.0309, -1.5463, 0.5154])
check("gradients add to 0", r(float(gx.sum()), 6),0)
check("gamma and beta gradients", [r(float((G * xhat).sum()), 4), float(G.sum())],[2.4053, 1.5])
check("check yourself", [1 + 0.5, 0.0],[1.5, 0])

finish()
