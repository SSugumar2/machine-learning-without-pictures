# Checks every number in 13-neural-network-basics/01-one-neuron-and-the-perceptron.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


DATA_AND = [((0, 0), 0), ((0, 1), 0), ((1, 0), 0), ((1, 1), 1)]
DATA_XOR = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]


def fire(w, b, x):
    return 1 if w[0] * x[0] + w[1] * x[1] + b > 0 else 0


def train(data, rounds, rate=1.0):
    w, b = [0.0, 0.0], 0.0
    log = []
    for epoch in range(rounds):
        mistakes = 0
        for x, y in data:
            err = y - fire(w, b, x)
            if err:
                mistakes += 1
                w = [w[0] + rate * err * x[0], w[1] + rate * err * x[1]]
                b += rate * err
            log.append((epoch + 1, x, err, w[:], b))
        if mistakes == 0:
            return w, b, epoch + 1, log
    return w, b, None, log


check("one neuron: inputs (1, 0), weights (0.6, 0.4), bias -0.5: sum and output", [r(0.6 * 1 + 0.4 * 0 - 0.5), fire((0.6, 0.4), -0.5, (1, 0))],[0.1, 1])
w, b, epochs, log = train(DATA_AND, 20)
check("AND: first 6 updates (round, input, error, w1, w2, b)", [[e, list(x), err, ww[0], ww[1], bb] for e, x, err, ww, bb in log[:6]],[1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 0, 0, -1, 1, 1, 0, 2, 0, 1, -1, 1, 0, -1])
check("AND: final weights, bias, rounds needed", [w[0], w[1], b, epochs],[2, 1, -2, 6])
check("AND: outputs", [fire(w, b, x) for x, y in DATA_AND],[0, 0, 0, 1])
wx, bx, ex, logx = train(DATA_XOR, 100)
check("XOR: converged? (None means never)", [ex is None],True)
check("XOR: right answers after 100 rounds", sum(fire(wx, bx, x) == y for x, y in DATA_XOR),2)
# why XOR fails: try every w1, w2, b from -3 to 3 in steps of 0.25
grid = [k / 4 for k in range(-12, 13)]
found = sum(all(fire((w1, w2), bb, x) == y for x, y in DATA_XOR) for w1 in grid for w2 in grid for bb in grid)
found_and = sum(all(fire((w1, w2), bb, x) == y for x, y in DATA_AND) for w1 in grid for w2 in grid for bb in grid)
check("settings tried, and how many solve AND and XOR", [len(grid) ** 3, found_and, found],[15625, 364, 0])
check("check yourself", [r(0.5 * 1 + 0.5 * 1 - 0.7, 1), fire((0.5, 0.5), -0.7, (1, 1))],[0.3, 1])

finish()
