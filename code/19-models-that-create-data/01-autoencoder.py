# Checks every number in 19-models-that-create-data/01-autoencoder.md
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
t = rng.uniform(-2, 2, 200)
X = np.column_stack([t, 0.5 * t]) + rng.normal(0, 0.1, (200, 2))
X = X - X.mean(0)
we = np.array([0.1, 0.1])     # encoder: 2 numbers to 1
wd = np.array([0.1, 0.1])     # decoder: 1 number back to 2


def loss(we, wd):
    z = X @ we
    return float(((np.outer(z, wd) - X) ** 2).sum(1).mean())


losses = [loss(we, wd)]
for step in range(2000):
    z = X @ we
    R = np.outer(z, wd) - X
    g_wd = 2 * (R * z[:, None]).mean(0)
    g_we = 2 * X.T @ (R @ wd) / len(X)
    we, wd = we - 0.05 * g_we, wd - 0.05 * g_wd
    if step in (9, 99, 1999):
        losses.append(loss(we, wd))
check("reconstruction error at start, after 10, 100, 2000 steps", [r(v, 4) for v in losses],[1.7696, 0.7408, 0.0106, 0.0106])
d = wd / np.linalg.norm(wd)
pc = np.linalg.eigh(np.cov(X.T))[1][:, -1]
check("decoder direction and first principal direction (up to sign)", [r(abs(d[0]), 3), r(abs(d[1]), 3), r(abs(pc[0]), 3), r(abs(pc[1]), 3)],[0.89, 0.457, 0.89, 0.457])
check("error of keeping only the first principal component", r(float(np.linalg.eigvalsh(np.cov(X.T, bias=True))[0]), 4),0.0106)
x0 = X[0]
check("one point: input, code, rebuilt", [r(v, 3) for v in x0] + [r(float(x0 @ we), 3)] + [r(v, 3) for v in float(x0 @ we) * wd],[0.329, 0.156, 0.364, 0.324, 0.166])
check("deep autoencoder 784-128-32-128-784 parameters", (784 * 128 + 128) + (128 * 32 + 32) + (32 * 128 + 128) + (128 * 784 + 784),209968)
check("compression: 784 numbers to 32", r(784 / 32, 1),24.5)
check("conv encoder 28 by 28 by 1, two stride-2 layers: sizes", [28 // 2, 28 // 4],[14, 7])
check("check yourself", [r(100 / 10, 1)],10)

finish()
