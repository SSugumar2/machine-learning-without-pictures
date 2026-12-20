# Checks every number in 06-regression-models/14-poisson-regression.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


BOARDS, CALLS = [0, 1, 2, 3, 4], [1, 3, 2, 7, 9]


def mean_count(x, w, b):
    return math.exp(w * x + b)


def cost(w, b):
    return sum(mean_count(x, w, b) - y * (w * x + b) for x, y in zip(BOARDS, CALLS)) / len(CALLS)


def gradient(w, b):
    errors = [mean_count(x, w, b) - y for x, y in zip(BOARDS, CALLS)]
    n = len(CALLS)
    return sum(e * x for e, x in zip(errors, BOARDS)) / n, sum(errors) / n


def fit(rate=0.02, steps=50000):
    w, b = 0.0, 0.0
    for _ in range(steps):
        grad_w, grad_b = gradient(w, b)
        w = w - rate * grad_w
        b = b - rate * grad_b
    return w, b


w, b = fit()
check("weights", [r(w), r(b)],[0.502, 0.237])
check("means", [r(mean_count(x, w, b), 2) for x in BOARDS],[1.27, 2.09, 3.46, 5.72, 9.45])
check("factor, start", [r(math.exp(w), 2), r(math.exp(b), 2)],[1.65, 1.27])
check("sums agree", [r(sum(mean_count(x, w, b) for x in BOARDS)), sum(CALLS)],[22, 22])
check("first gradient", [gradient(0, 0)[0], gradient(0, 0)[1]],[-10.8, -3.4])
check("first errors", [1 - y for y in CALLS],[0, -2, -1, -6, -8])
check("step 1", [r(-0.02 * gradient(0, 0)[0], 3), r(-0.02 * gradient(0, 0)[1], 3)],[0.216, 0.068])
n = 5
mx, my = 2, sum(CALLS) / 5
m = sum((x - mx) * (y - my) for x, y in zip(BOARDS, CALLS)) / 10
check("straight line", [r(m, 2), r(my - m * mx, 2), [r(m * x + my - m * mx, 2) for x in (-1, 0, 4, 6)]],[2, 0.4, -1.6, 0.4, 8.4, 12.4])
check("poisson at 6", r(mean_count(6, w, b), 1),25.8)
check("exposure", [r(12 / 4), r(10 / 2), r(math.log(4), 3), r(math.exp(math.log(4) + math.log(3)))],[3, 5, 1.386, 12])
dev = 2 * sum(y * math.log(y / mean_count(x, w, b)) - (y - mean_count(x, w, b)) for x, y in zip(BOARDS, CALLS))
null = 2 * sum(y * math.log(y / my) - (y - my) for y in CALLS)
check("deviance", [r(dev), r(null), r(1 - dev / null, 2)],[1.423, 10.966, 0.87])
pear = sum((y - mean_count(x, w, b)) ** 2 / mean_count(x, w, b) for x, y in zip(BOARDS, CALLS)) / 3
check("spread check", r(pear, 2),0.46)
import numpy as np
import statsmodels.api as sm
g = sm.GLM(np.array(CALLS, float), sm.add_constant(np.array(BOARDS, float)), family=sm.families.Poisson()).fit()
check("same as statsmodels", [r(g.params[1]), r(g.params[0]), r(g.deviance)],[0.502, 0.237, 1.423])
check("check yourself", [r(math.exp(0.1), 3), r(math.exp(0.7), 2)],[1.105, 2.01])
check("changes", [r(mean_count(x + 1, w, b) - mean_count(x, w, b), 2) for x in (0, 1, 2, 3)], [0.83, 1.37, 2.26, 3.73])

finish()
