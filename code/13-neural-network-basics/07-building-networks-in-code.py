# Checks every number in 13-neural-network-basics/07-building-networks-in-code.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np


class Dense:
    def __init__(self, n_in, n_out, act, rng):
        self.W = rng.normal(0, math.sqrt(2 / n_in), size=(n_in, n_out))
        self.b = np.zeros(n_out)
        self.act = act

    def __call__(self, x):
        return self.act(x @ self.W + self.b)

    def count(self):
        return self.W.size + self.b.size


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def count(self):
        return sum(layer.count() for layer in self.layers)


relu = lambda z: np.maximum(z, 0)
ident = lambda z: z
rng = np.random.default_rng(0)
model = Sequential([Dense(784, 128, relu, rng), Dense(128, 64, relu, rng), Dense(64, 10, ident, rng)])
check("parameters per layer", [layer.count() for layer in model.layers],[100480, 8256, 650])
check("total parameters", model.count(),109386)
out = model(np.zeros((32, 784)))
check("output shape for a batch of 32", list(out.shape),[32, 10])


class TwoInputs:
    """Like the Functional style: two inputs joined in the middle."""

    def __init__(self, rng):
        self.a = Dense(10, 8, relu, rng)
        self.b = Dense(5, 8, relu, rng)
        self.head = Dense(16, 1, ident, rng)

    def __call__(self, x1, x2):
        return self.head(np.concatenate([self.a(x1), self.b(x2)], axis=1))

    def count(self):
        return self.a.count() + self.b.count() + self.head.count()


m2 = TwoInputs(rng)
check("two-input model: parameters, output shape", [m2.count(), list(m2(np.zeros((4, 10)), np.zeros((4, 5))).shape)],[153, 4, 1])
check("check yourself", [20 * 30 + 30, 30 * 1 + 1],[630, 31])

finish()
