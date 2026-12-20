# Checks every number in 03-loss-and-cost-functions/01-loss-cost-and-objective.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


KM, FARE = [1, 2, 3, 4], [40, 70, 70, 90]


def loss(y_pred, y):
    return (y_pred - y) ** 2


def cost(m, c):
    total = 0
    for x, y in zip(KM, FARE):
        total += loss(m * x + c, y)
    return total / len(KM)


def objective(m, c, strength):
    return cost(m, c) + strength * m ** 2


check("losses of line 1", [loss(15 * x + 30, y) for x, y in zip(KM, FARE)],[25, 100, 25, 0])
check("losses of line 2", [loss(14 * x + 32, y) for x, y in zip(KM, FARE)],[36, 100, 16, 4])
check("predictions of line 2", [14 * x + 32 for x in KM],[46, 60, 74, 88])
check("costs", [cost(15, 30), cost(14, 32)],[37.5, 39])
check("penalties", [r(0.1 * 225), r(0.1 * 196)],[22.5, 19.6])
check("objectives", [r(objective(15, 30, 0.1)), r(objective(14, 32, 0.1))],[60, 58.6])
check("slopes at m 15", [r(nudge(lambda m: cost(m, 30), 15)), r(nudge(lambda m: objective(m, 30, 0.1), 15))],[0, 3])
check("bottom moves", [r(225 / 15.2, 2), r(nudge(lambda m: objective(m, 30, 0.1), 225 / 15.2))],[14.8, 0])
check("cost and objective, c 30", [[r(cost(m, 30), 2), r(objective(m, 30, 0.1), 2)] for m in (13, 14, 15, 16)],[67.5, 84.4, 45, 64.6, 37.5, 60, 45, 70.6])
check("weighted cost, ride B counts 3 times", (25 + 3 * 100 + 25 + 0) / 6,58.3333333333)
check("sum and mean of 8 rides", [150 * 2, 300 / 8],[300, 37.5])

finish()
