# Checks every number in 09-clustering-reduction-and-patterns/11-self-organising-map.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


GRID = [0, 1, 2]
W = [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]


def bmu(x, w):
    return min(range(len(w)), key=lambda k: math.dist(x, w[k]))


def update(x, w, rate, sigma):
    b = bmu(x, w)
    out = []
    for k in range(len(w)):
        h = math.exp(-(GRID[k] - GRID[b]) ** 2 / (2 * sigma * sigma))
        out.append([a + rate * h * (xi - a) for a, xi in zip(w[k], x)])
    return out, b


x = (4.0, 0.0)
check("distances from (4, 0) to each neuron", [r(math.dist(x, w)) for w in W],[3.162, 2.828, 3.162])
check("best matching unit", bmu(x, W),1)
check("neighbourhood strength for grid distance 0, 1, 2, sigma 1", [r(math.exp(-d * d / 2)) for d in (0, 1, 2)],[1, 0.607, 0.135])
W1, b = update(x, W, 0.5, 1.0)
check("weights after one step, rate 0.5", [[r(v) for v in w] for w in W1],[1.91, 0.697, 3, 1, 3.303, 2.09])
DATA = [(0, 0), (0, 1), (1, 0), (9, 9), (9, 8), (8, 9), (5, 0), (5, 1)]
import random
rng = random.Random(0)
w = [[4.0, 4.0], [5.0, 5.0], [4.0, 5.0]]
steps = 300
for t in range(steps):
    rate = 0.5 * (1 - t / steps) + 0.01
    sigma = 1.0 * (1 - t / steps) + 0.1
    w, _ = update(rng.choice(DATA), w, rate, sigma)
check("trained weights", [[r(v, 1) for v in ww] for ww in w],[0.4, 0.3, 4.9, 0.7, 8.5, 8.5])
check("winner for each data point", [bmu(p, w) for p in DATA],[0, 0, 0, 2, 2, 2, 1, 1])
check("quantisation error", r(sum(math.dist(p, w[bmu(p, w)]) for p in DATA) / len(DATA), 2),0.63)
check("grid neighbours are also near in the data: distances n0-n1, n1-n2, n0-n2", [r(math.dist(w[0], w[1]), 1), r(math.dist(w[1], w[2]), 1), r(math.dist(w[0], w[2]), 1)],[4.6, 8.6, 11.6])
check("check yourself", [r(2 + 0.5 * 1 * (6 - 2), 1), r(math.exp(-1 / 2), 3)],[4, 0.607])

finish()
