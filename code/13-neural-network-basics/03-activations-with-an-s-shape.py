# Checks every number in 13-neural-network-basics/03-activations-with-an-s-shape.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


PTS = [-4, -1, 0, 1, 4]


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def hard_sigmoid(z):
    return min(1.0, max(0.0, z / 6 + 0.5))


check("step at the points", [1 if z > 0 else 0 for z in PTS],[0, 0, 0, 1, 1])
check("sigmoid at the points", [r(sigmoid(z), 4) for z in PTS],[0.018, 0.2689, 0.5, 0.7311, 0.982])
check("tanh at the points", [r(math.tanh(z), 4) for z in PTS],[-0.9993, -0.7616, 0, 0.7616, 0.9993])
check("hard sigmoid at the points", [r(hard_sigmoid(z), 4) for z in PTS],[0, 0.3333, 0.5, 0.6667, 1])
check("sigmoid slope s(1 - s) at the points", [r(sigmoid(z) * (1 - sigmoid(z)), 4) for z in PTS],[0.0177, 0.1966, 0.25, 0.1966, 0.0177])
check("tanh slope 1 - t^2 at the points", [r(1 - math.tanh(z) ** 2, 4) for z in PTS],[0.0013, 0.42, 1, 0.42, 0.0013])
check("slopes by nudge at 1: sigmoid, tanh", [r(nudge(sigmoid, 1), 4), r(nudge(math.tanh, 1), 4)],[0.1966, 0.42])
check("tanh(1) = 2 sigmoid(2) - 1", [r(math.tanh(1), 6), r(2 * sigmoid(2) - 1, 6)],[0.761594, 0.761594])
check("largest slopes: sigmoid at 0, tanh at 0", [sigmoid(0) * (1 - sigmoid(0)), 1 - math.tanh(0) ** 2],[0.25, 1])
check("slope after 5 sigmoid layers at best", 0.25 ** 5,0.0009765625)
check("check yourself", [r(sigmoid(2), 3), r(sigmoid(2) * (1 - sigmoid(2)), 3)],[0.881, 0.105])

finish()
