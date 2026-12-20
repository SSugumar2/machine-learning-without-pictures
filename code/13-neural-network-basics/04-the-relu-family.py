# Checks every number in 13-neural-network-basics/04-the-relu-family.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


PTS = [-2, -0.5, 0.5, 2]
SELU_A, SELU_L = 1.6732632423543772, 1.0507009873554805


def relu(z):
    return max(0.0, z)


def leaky(z, a=0.01):
    return z if z > 0 else a * z


def elu(z, a=1.0):
    return z if z > 0 else a * (math.exp(z) - 1)


def selu(z):
    return SELU_L * (z if z > 0 else SELU_A * (math.exp(z) - 1))


def gelu(z):
    return 0.5 * z * (1 + math.erf(z / math.sqrt(2)))


def swish(z):
    return z / (1 + math.exp(-z))


def softplus(z):
    return math.log(1 + math.exp(z))


def mish(z):
    return z * math.tanh(softplus(z))


FUNCS = [("relu", relu), ("leaky 0.01", leaky), ("prelu a 0.25", lambda z: leaky(z, 0.25)), ("elu", elu), ("selu", selu),
         ("gelu", gelu), ("swish", swish), ("softplus", softplus), ("mish", mish)]
check("values at -2, -0.5, 0.5, 2 for relu, leaky, prelu, elu, selu, gelu, swish, softplus, mish",
      [[r(f(z), 3) for z in PTS] for name, f in FUNCS], [0, 0, 0.5, 2, -0.02, -0.005, 0.5, 2, -0.5, -0.125, 0.5, 2, -0.865, -0.393, 0.5, 2, -1.52, -0.692, 0.525, 2.101, -0.046, -0.154, 0.346, 1.954, -0.238, -0.189, 0.311, 1.762, 0.127, 0.474, 0.974, 2.127, -0.253, -0.221, 0.375, 1.944])
check("slopes at -2 by nudge, same order", [r(nudge(f, -2), 3) for name, f in FUNCS],[0, 0.01, 0.25, 0.135, 0.238, -0.085, -0.091, 0.119, -0.108])
check("slopes at 2 by nudge, same order", [r(nudge(f, 2), 3) for name, f in FUNCS],[1, 1, 1, 1, 1.051, 1.085, 1.091, 0.881, 1.069])
check("softplus slope is the sigmoid: at 1", [r(nudge(softplus, 1), 4), r(1 / (1 + math.exp(-1)), 4)],[0.7311, 0.7311])
import random
rng = random.Random(0)
zs = [rng.gauss(0, 1) for _ in range(200000)]
out = [selu(z) for z in zs]
m = sum(out) / len(out)
v = sum((o - m) ** 2 for o in out) / len(out)
check("selu keeps mean 0 and variance 1 for standard normal input", [r(m, 2), r(v, 2)],[0, 1])
check("share of dead relu outputs for standard normal input", r(sum(z <= 0 for z in zs) / len(zs), 2),0.5)
check("check yourself", [relu(-3), leaky(-3), r(elu(-3), 3)],[0, -0.03, -0.95])

finish()
