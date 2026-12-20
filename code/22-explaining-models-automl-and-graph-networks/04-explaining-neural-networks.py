# Checks every number in 22-explaining-models-automl-and-graph-networks/04-explaining-neural-networks.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
W1 = np.array([[1.0, -1.0], [0.5, 2.0]])     # 2 inputs to 2 hidden
w2 = np.array([1.0, 0.5])
b1 = np.array([-1.5, 0.0])


def f(x):
    return float(w2 @ np.maximum(0, W1 @ x + b1))


def grad(x):
    h = W1 @ x + b1
    return (w2 * (h > 0)) @ W1


x = np.array([3.0, 0.5])
check("hidden values and output", [(W1 @ x).tolist(), f(x)],[2.5, 2.5, 2.25])
check("saliency: slope of the output for each input", grad(x).tolist(),[1.25, 0])
check("nudge test", [r(nudge(lambda v: f(np.array([v, 0.5])), 3.0), 4), r(nudge(lambda v: f(np.array([3.0, v])), 0.5), 4)],[1.25, 0])
check("gradient times input", (grad(x) * x).tolist(),[3.75, 0])
steps = 50
ig = np.zeros(2)
for k in range(1, steps + 1):
    ig += grad(x * k / steps)
ig = x * ig / steps
check("hidden unit 1 switches on at this share of the path", r(1.5 / (W1[0] @ x), 3), 0.6)
check("integrated gradients from 0, 50 steps", [r(v, 4) for v in ig],[1.95, 0.3])
check("they add up to f(x) - f(0)", [r(float(ig.sum()), 4), f(x) - f(np.zeros(2))],[2.25, 2.25])
A1 = np.array([[1.0, 0, 0], [2, 1, 0], [0, 0, 0]])
A2 = np.array([[0.0, 0, 1], [0, 1, 2], [0, 1, 1]])
wa, wb = 0.8, -0.3                  # class score = wa * mean(A1) + wb * mean(A2)
score = wa * A1.mean() + wb * A2.mean()
check("class score", r(score, 4),0.1556)
eps_ = 1e-6
alpha = []
for A, other, w_ in ((A1, A2, 0), (A2, A1, 1)):
    sl = []
    for i in range(3):
        for j in range(3):
            Ap = A.copy(); Ap[i, j] += eps_
            s2 = wa * (Ap if w_ == 0 else other).mean() + wb * (other if w_ == 0 else Ap).mean()
            sl.append((s2 - score) / eps_)
    alpha.append(float(np.mean(sl)))
check("Grad-CAM channel weights: average slope of the score over each map", [r(v, 4) for v in alpha], [0.0889, -0.0333])
cam = np.maximum(0, alpha[0] * A1 + alpha[1] * A2)
check("Grad-CAM map, row by row", [[r(v, 3) for v in row] for row in cam], [0.089, 0, 0, 0.178, 0.056, 0, 0, 0, 0])
check("scaled so the largest is 1", [[r(v, 3) for v in row] for row in cam / cam.max()], [0.5, 0, 0, 1, 0.312, 0, 0, 0, 0])
check("check yourself", [r(3 * (0.5 + 1) / 2, 2), 2.0 * 3.0], [2.25, 6])

finish()
