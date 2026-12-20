# Checks every number in 15-training-deep-networks-well/01-l1-l2-and-weight-decay.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
from tinynet import accuracy, forward, init, make_data, train
TRAIN = make_data(60, 0, flip=0.15)
VALID = make_data(1000, 1)
SIZES = [2, 64, 64, 1]


def l2_step(w, g, rate, lam):
    return w - rate * (g + lam * w)


def l1_step(w, g, rate, lam):
    return w - rate * (g + lam * np.sign(w))


check("one weight 0.8, gradient 0.1, rate 0.1, lambda 0.5: plain, L2, L1", [r(0.8 - 0.1 * 0.1, 4), r(l2_step(0.8, 0.1, 0.1, 0.5), 4), r(l1_step(0.8, 0.1, 0.1, 0.5), 4)],[0.79, 0.75, 0.74])
check("a weight 0.02 with no gradient: 5 steps of L2 and of L1, rate 0.1, lambda 0.5", [r(0.02 * (1 - 0.05) ** 5, 5), r(max(0.0, 0.02 - 5 * 0.05), 5)],[0.01548, 0])
base, lb = train(SIZES, (TRAIN, VALID), every=2000)
p2, l2 = train(SIZES, (TRAIN, VALID), l2=0.01, every=2000)
p1, l1 = train(SIZES, (TRAIN, VALID), l1=0.0005, every=2000)
pd, ld = train(SIZES, (TRAIN, VALID), decay=0.01, every=2000)
check("no penalty: step, train loss, valid loss, train acc, valid acc", [[s, r(a), r(b), r(c, 2), r(d, 3)] for s, a, b, c, d in lb],[0, 0.779, 0.803, 0.32, 0.302, 2000, 0.058, 0.501, 0.98, 0.869, 4000, 0.017, 0.689, 0.98, 0.86, 6000, 0.005, 0.827, 1, 0.856])
check("L2 0.01", [[s, r(a), r(b), r(c, 2), r(d, 3)] for s, a, b, c, d in l2],[0, 0.779, 0.803, 0.32, 0.302, 2000, 0.257, 0.29, 0.9, 0.87, 4000, 0.255, 0.284, 0.92, 0.871, 6000, 0.253, 0.278, 0.92, 0.877])
check("L1 0.0005", [[s, r(a), r(b), r(c, 2), r(d, 3)] for s, a, b, c, d in l1],[0, 0.779, 0.803, 0.32, 0.302, 2000, 0.079, 0.405, 0.98, 0.862, 4000, 0.053, 0.485, 0.98, 0.858, 6000, 0.033, 0.543, 0.98, 0.858])
check("weight decay 0.01 gives the same as L2 0.01 with plain descent", [r(ld[-1][2], 6), r(l2[-1][2], 6)],[0.278422, 0.27845])


def sizes(params):
    W = np.concatenate([w.ravel() for w, b in params])
    return [r(float(np.abs(W).mean()), 3), r(float((np.abs(W) < 0.01).mean()), 3)]


check("average size of weights and share below 0.01: none, L2, L1", [sizes(base), sizes(p2), sizes(p1)],[0.211, 0.03, 0.024, 0.685, 0.042, 0.908])
# Adam with L2 against AdamW, one step on one weight
w, g, lam, lr = 2.0, 0.001, 0.1, 0.01
g_l2 = g + lam * w
m, v = 0.1 * g_l2, 0.001 * g_l2 ** 2
adam_l2 = w - lr * (m / 0.1) / (math.sqrt(v / 0.001) + 1e-8)
m2, v2 = 0.1 * g, 0.001 * g ** 2
adamw = w - lr * (m2 / 0.1) / (math.sqrt(v2 / 0.001) + 1e-8) - lr * lam * w
check("first Adam step on w 2: with L2 in the gradient, and AdamW", [r(adam_l2, 4), r(adamw, 4)],[1.99, 1.988])
check("check yourself", [r(1.0 - 0.1 * (0.2 + 0.1 * 1.0), 3), r(1.0 - 0.1 * (0.2 + 0.1), 3)],[0.97, 0.97])

finish()
