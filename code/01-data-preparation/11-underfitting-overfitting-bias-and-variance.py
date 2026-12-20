# Checks every number in 01-data-preparation/11-underfitting-overfitting-bias-and-variance.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import random


def truth(x):
    return x * x


def fit(xs, ys, degree):
    rows = [[x ** k for k in range(degree + 1)] for x in xs]
    k = degree + 1
    return solve([[sum(a[i] * a[j] for a in rows) for j in range(k)] for i in range(k)], [sum(a[i] * y for a, y in zip(rows, ys)) for i in range(k)])


def predict(w, x):
    return sum(c * x ** k for k, c in enumerate(w))


def bias_and_variance(degree, at, sets=2000, seed=1):
    rng = random.Random(seed)
    xs = [-1, -0.5, 0, 0.5, 1]
    guesses = []
    for _ in range(sets):
        ys = [truth(x) + rng.gauss(0, 0.3) for x in xs]
        guesses.append(predict(fit(xs, ys, degree), at))
    mean = sum(guesses) / sets
    return (mean - truth(at)) ** 2, sum((g - mean) ** 2 for g in guesses) / sets


rows = [[d] + [r(v, 4) for v in bias_and_variance(d, 0.8)] for d in (0, 1, 2, 4)]
check("bias squared and variance at x 0.8", rows,[0, 0.0193, 0.0178, 1, 0.0183, 0.0404, 2, 0, 0.0422, 4, 0.0001, 0.1339])
check("totals with noise 0.09", [r(a + b + 0.09, 3) for _, a, b in rows],[0.127, 0.149, 0.132, 0.224])
check("true value at 0.8", truth(0.8),0.64)
check("degree 0 always guesses the mean of the truth", r(sum(truth(x) for x in (-1, -0.5, 0, 0.5, 1)) / 5, 2),0.5)
rng = random.Random(7)
def errors(n):
    xs = [rng.uniform(-1, 1) for _ in range(n)]
    ys = [truth(x) + rng.gauss(0, 0.3) for x in xs]
    w = fit(xs, ys, 4)
    vx = [i / 50 - 1 for i in range(101)]
    train = sum((predict(w, x) - y) ** 2 for x, y in zip(xs, ys)) / n
    new = sum((predict(w, x) - truth(x)) ** 2 for x in vx) / len(vx) + 0.09
    return [r(train, 3), r(new, 3)]
check("learning curve, degree 4", [errors(n) for n in (6, 10, 20, 100, 1000)],[0.006, 3.695, 0.04, 0.118, 0.067, 0.136, 0.095, 0.094, 0.093, 0.091])
check("check yourself", [r(0.01 + 0.04 + 0.09, 2)],0.14)

finish()
