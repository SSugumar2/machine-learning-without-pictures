# Checks every number in 03-loss-and-cost-functions/05-binary-cross-entropy.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


TRUTH, P = [1, 0, 1], [0.9, 0.2, 0.3]


def bce(y, p):
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def bce_with_logits(y, z):
    return max(z, 0) - z * y + math.log(1 + math.exp(-abs(z)))


L = [bce(y, p) for y, p in zip(TRUTH, P)]
check("losses, cost", [[r(v) for v in L], r(sum(L) / 3)],[0.105, 0.223, 1.204, 0.511])
G = (0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99)
check("curve, truth 1", [r(bce(1, p), 2) for p in G],[4.61, 2.3, 1.2, 0.69, 0.36, 0.11, 0.01])
check("curve, truth 0", [r(bce(0, p), 2) for p in G],[0.01, 0.11, 0.36, 0.69, 1.2, 2.3, 4.61])
check("scores to chances", [r(sigmoid(z)) for z in (-2, 0, 2)],[0.119, 0.5, 0.881])
check("with logits", [r(bce_with_logits(1, 2)), r(bce_with_logits(0, 2)), r(bce(1, sigmoid(2))), r(bce(0, sigmoid(2)))],[0.127, 2.127, 0.127, 2.127])
check("large score", [bce_with_logits(0, 1000), bce_with_logits(1, 1000)],[1000, 0])
check("gradient for the score is p minus y", [r(nudge(lambda z: bce_with_logits(y, z), 2)) for y in (1, 0)],[-0.119, 0.881])
check("p minus y", [r(sigmoid(2) - 1), r(sigmoid(2))],[-0.119, 0.881])
check("slope against p", [r(nudge(lambda p: bce(1, p), p), 2) for p in (0.1, 0.5, 0.9)],[-10, -2, -1.11])
check("squared error would give", [r(nudge(lambda z: (sigmoid(z) - 1) ** 2, z), 4) for z in (-6, 0)],[-0.0049, -0.25])
check("cross-entropy gives", [r(sigmoid(z) - 1, 4) for z in (-6, 0)],[-0.9975, -0.5])
check("check yourself", [r(bce(1, 0.8)), r(bce(0, 0.8))],[0.223, 1.609])

finish()
