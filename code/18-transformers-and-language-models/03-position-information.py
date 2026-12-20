# Checks every number in 18-transformers-and-language-models/03-position-information.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
D = 4


def sinusoid(pos):
    out = []
    for i in range(D // 2):
        w = 1 / 10000 ** (2 * i / D)
        out += [math.sin(pos * w), math.cos(pos * w)]
    return out


check("sine-cosine codes for positions 0 to 3", [[r(v, 4) for v in sinusoid(p)] for p in range(4)],[0, 1, 0, 1, 0.8415, 0.5403, 0.01, 1, 0.9093, -0.4161, 0.02, 0.9998, 0.1411, -0.99, 0.03, 0.9996])
check("wavelengths of the two pairs", [r(2 * math.pi, 3), r(2 * math.pi * 100, 1)],[6.283, 628.3])
# moving by k positions is a rotation of each pair
k, w = 2, 1.0
rot = np.array([[math.cos(k * w), -math.sin(k * w)], [math.sin(k * w), math.cos(k * w)]])
p1 = np.array(sinusoid(1)[:2])
check("first pair at position 1, rotated by 2 steps, equals position 3", [[r(v, 4) for v in p1 @ rot], [r(v, 4) for v in sinusoid(3)[:2]]],[0.1411, -0.99, 0.1411, -0.99])
# rotary: rotate q and k by their positions; the dot depends only on the distance
q, kv = np.array([1.0, 0.5]), np.array([0.3, -0.8])


def rope(v, pos, theta=0.5):
    a = pos * theta
    return np.array([v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)])


check("rotary dot products for positions (5, 2), (8, 5), (2, 5)", [r(float(rope(q, 5) @ rope(kv, 2)), 4), r(float(rope(q, 8) @ rope(kv, 5)), 4), r(float(rope(q, 2) @ rope(kv, 5)), 4)],[-0.9547, -0.9547, 0.9405])
check("learned positions: a table of 512 positions by 768 numbers", 512 * 768,393216)
bias = {-2: -1.0, -1: -0.5, 0: 0.0, 1: -0.5, 2: -1.0}
check("relative bias added to the score for distances -2 to 2", [bias[d] for d in range(-2, 3)],[-1, -0.5, 0, -0.5, -1])
check("check yourself", [r(math.sin(0), 1), r(math.cos(0), 1)],[0, 1])

finish()
