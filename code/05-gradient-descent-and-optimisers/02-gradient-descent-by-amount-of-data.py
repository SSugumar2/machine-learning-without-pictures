# Checks every number in 05-gradient-descent-and-optimisers/02-gradient-descent-by-amount-of-data.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


import random

X, Y = [1, 2, 3, 4], [3, 3, 7, 7]


def gradient(w, rows):
    total = 0
    for i in rows:
        total += 2 * (w * X[i] - Y[i]) * X[i]
    return total / len(rows)


def one_epoch(w, rate, batches):
    path = [w]
    for rows in batches:
        w = w - rate * gradient(w, rows)
        path.append(w)
    return path


best = sum(x * y for x, y in zip(X, Y)) / sum(x * x for x in X)
check("best w", r(best),1.933)
check("single gradients at 0", [gradient(0, [i]) for i in range(4)],[-6, -12, -42, -56])
check("their average, and the batch", [sum(gradient(0, [i]) for i in range(4)) / 4, gradient(0, [0, 1, 2, 3])],[-29, -29])
check("pairs and their average", [gradient(0, [0, 1]), gradient(0, [2, 3]), (gradient(0, [0, 1]) + gradient(0, [2, 3])) / 2],[-9, -49, -29])
check("batch epoch", [r(w) for w in one_epoch(0, 0.02, [[0, 1, 2, 3]])],[0, 0.58])
check("stochastic epoch", [r(w) for w in one_epoch(0, 0.02, [[0], [1], [2], [3]])],[0, 0.12, 0.341, 1.058, 1.501])
check("stochastic gradients", [r(gradient(w, [i])) for i, w in enumerate(one_epoch(0, 0.02, [[0], [1], [2], [3]])[:4])],[-6, -11.04, -35.866, -22.14])
check("mini-batch epoch", [r(w) for w in one_epoch(0, 0.02, [[0, 1], [2, 3]])],[0, 0.18, 1.07])
check("single gradients at the best w", [[r(gradient(best, [i])) for i in range(4)], r(sum(gradient(best, [i]) for i in range(4)))],[-2.133, 3.467, -7.2, 5.867, 0])
def last_ten(batches, epochs=60):
    w, out = 0, []
    for _ in range(epochs):
        for v in one_epoch(w, 0.02, batches)[1:]:
            w = v
            out.append(v)
    return [r(min(out[-8:])), r(max(out[-8:]))]
check("range of w late in training: batch, mini, single", [last_ten([[0, 1, 2, 3]], 200), last_ten([[0, 1], [2, 3]]), last_ten([[0], [1], [2], [3]])],[1.933, 1.933, 1.931, 1.945, 1.827, 2.009])
check("updates per epoch", [1000 / 1000, 1000 / 50, 1000 / 1],[1, 20, 1000])
check("accumulation", [(gradient(0, [0, 1]) + gradient(0, [2, 3])) / 2],-29)
check("check yourself", [6000 / 60, 10 * 100],[100, 1000])

finish()
