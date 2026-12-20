# Checks every number in 14-backpropagation/01-backpropagation-through-one-neuron.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


X = (2.0, 3.0)
W = [0.5, -0.4]
B, TARGET = 0.1, 1.0


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def loss_of(w1, w2, b):
    a = sigmoid(w1 * X[0] + w2 * X[1] + b)
    return 0.5 * (a - TARGET) ** 2


z = W[0] * X[0] + W[1] * X[1] + B
a = sigmoid(z)
L = 0.5 * (a - TARGET) ** 2
check("forward: z, a, loss", [r(z, 4), r(a, 4), r(L, 4)],[-0.1, 0.475, 0.1378])
dL_da = a - TARGET
da_dz = a * (1 - a)
dL_dz = dL_da * da_dz
check("backward: dL/da, da/dz, dL/dz", [r(dL_da, 4), r(da_dz, 4), r(dL_dz, 4)],[-0.525, 0.2494, -0.1309])
grads = [dL_dz * X[0], dL_dz * X[1], dL_dz]
check("gradients for w1, w2, b", [r(g, 4) for g in grads],[-0.2618, -0.3928, -0.1309])
check("nudge test for w1, w2, b", [r(nudge(lambda v: loss_of(v, W[1], B), W[0]), 4), r(nudge(lambda v: loss_of(W[0], v, B), W[1]), 4), r(nudge(lambda v: loss_of(W[0], W[1], v), B), 4)],[-0.2618, -0.3928, -0.1309])
RATE = 0.5
new = [W[0] - RATE * grads[0], W[1] - RATE * grads[1], B - RATE * grads[2]]
check("after one step of 0.5: w1, w2, b", [r(v, 4) for v in new],[0.6309, -0.2036, 0.1655])
check("loss before and after", [r(L, 4), r(loss_of(*new), 4)],[0.1378, 0.047])
check("check yourself", [r(-0.5 * 0.25 * 4, 3)],-0.5)

finish()
