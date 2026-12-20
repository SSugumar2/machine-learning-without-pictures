# Checks every number in 14-backpropagation/09-types-of-backpropagation-and-other-ways-to-train.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
DATA = [(1.0, 3.0), (2.0, 5.0), (3.0, 7.0)]   # y = 2x + 1


def grad(w, b, batch):
    gw = sum((w * x + b - y) * x for x, y in batch) / len(batch)
    gb = sum((w * x + b - y) for x, y in batch) / len(batch)
    return gw, gb


w, b = 0.0, 0.0
gw, gb = grad(w, b, DATA)
check("batch: one update from 0, 0 with rate 0.1", [r(w - 0.1 * gw, 4), r(b - 0.1 * gb, 4)],[1.1333, 0.5])
w2, b2 = 0.0, 0.0
steps = []
for x, y in DATA:
    g1, g2 = grad(w2, b2, [(x, y)])
    w2, b2 = w2 - 0.1 * g1, b2 - 0.1 * g2
    steps.append([r(w2, 4), r(b2, 4)])
check("online: after each of the three examples", steps,[0.3, 0.3, 1.12, 0.71, 1.999, 1.003])


def loss(w, b):
    return sum((w * x + b - y) ** 2 for x, y in DATA) / (2 * len(DATA))


num = nudge(lambda v: loss(v, 0.5), 1.5)
ana = grad(1.5, 0.5, DATA)[0]
check("gradient check at w 1.5, b 0.5: analytic, numeric, relative difference", [r(ana, 6), r(num, 6), abs(ana - num) / max(abs(ana), abs(num)) < 1e-7],[-3.333333, -3.333333, True])
wrong = ana * 1.01
check("a 1 percent bug: relative difference", r(abs(wrong - num) / max(abs(wrong), abs(num)), 4),0.0099)
# straight-through estimator: forward uses rounding, backward pretends it was the identity
x0 = 0.7
q = round(x0)
check("rounding forward, its true slope by nudge, slope used by STE", [q, nudge(lambda v: float(round(v)), x0), 1.0], [1, 0, 1])
# feedback alignment: a random fixed matrix B carries the error back instead of W2
rng = np.random.default_rng(0)
Xb = rng.normal(size=(64, 3))
Yb = Xb @ np.array([[1.0], [-2.0], [0.5]])
W1 = rng.normal(0, 0.5, size=(3, 8))
W2 = rng.normal(0, 0.5, size=(8, 1))
Bm = rng.normal(0, 0.5, size=(1, 8))


def mse():
    return float(((np.tanh(Xb @ W1) @ W2 - Yb) ** 2).mean())


start = mse()
for _ in range(2000):
    H = np.tanh(Xb @ W1)
    E = (H @ W2 - Yb) / len(Xb)
    W2 -= 0.1 * H.T @ E
    W1 -= 0.1 * Xb.T @ ((E @ Bm) * (1 - H ** 2))
check("feedback alignment: error before and after 2000 steps", [r(start, 3), r(mse(), 3)],[5.31, 0.01])
check("check yourself", [r(abs(2.0 - 2.02) / 2.02, 4)],0.0099)

finish()
