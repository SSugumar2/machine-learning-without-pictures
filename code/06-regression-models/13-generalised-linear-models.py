# Checks every number in 06-regression-models/13-generalised-linear-models.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


LINKS = {
    "identity": lambda score: score,
    "logit": lambda score: 1 / (1 + math.exp(-score)),
    "log": lambda score: math.exp(score),
}


def predict(rows, w, link):
    return [LINKS[link](sum(a * b for a, b in zip(row, w))) for row in rows]


def gradient(rows, ys, w, link):
    """The same line for all three, with their natural links."""
    means = predict(rows, w, link)
    return [sum((m - y) * row[j] for m, y, row in zip(means, ys, rows)) for j in range(len(w))]


def fit(rows, ys, link, steps=30):
    """Newton steps: the spread of each family is its weight."""
    spread = {"identity": lambda m: 1.0, "logit": lambda m: m * (1 - m), "log": lambda m: m}[link]
    w = [0.0] * len(rows[0])
    for _ in range(steps):
        s = [spread(m) for m in predict(rows, w, link)]
        k = len(w)
        bend = [[sum(v * row[i] * row[j] for v, row in zip(s, rows)) for j in range(k)] for i in range(k)]
        move = solve(bend, gradient(rows, ys, w, link))
        w = [a - b for a, b in zip(w, move)]
    return w


SC = (-2, 0, 1, 3)
check("three links", [[r(LINKS[k](s), 3) for s in SC] for k in ("identity", "logit", "log")],[-2, 0, 1, 3, 0.119, 0.5, 0.731, 0.953, 0.135, 1, 2.718, 20.086])
ROWS4 = [[1, x] for x in (1, 2, 3, 4)]
check("linear", [r(v) for v in fit(ROWS4, [40, 70, 70, 90], "identity")],[30, 15])
ROWS6 = [[1, x] for x in (1, 2, 3, 4, 5, 6)]
check("logistic", [r(v) for v in fit(ROWS6, [0, 0, 1, 0, 1, 1], "logit")],[-4.249, 1.214])
ROWS5 = [[1, x] for x in (0, 1, 2, 3, 4)]
check("poisson", [r(v) for v in fit(ROWS5, [1, 3, 2, 7, 9], "log")],[0.237, 0.502])
check("gradients are zero at the end", [[r(v) for v in gradient(ROWS5, [1, 3, 2, 7, 9], fit(ROWS5, [1, 3, 2, 7, 9], "log"), "log")]],[0, 0])
check("newton needs one step for linear", [r(v) for v in fit(ROWS4, [40, 70, 70, 90], "identity", 1)],[30, 15])
check("links turned round", [r(math.log(0.8 / 0.2), 3), r(math.log(5), 3)],[1.386, 1.609])
import numpy as np
import statsmodels.api as sm
out = []
for rows, ys, fam in ((ROWS4, [40, 70, 70, 90], sm.families.Gaussian()), (ROWS6, [0, 0, 1, 0, 1, 1], sm.families.Binomial()), (ROWS5, [1, 3, 2, 7, 9], sm.families.Poisson())):
    out += [r(v) for v in sm.GLM(np.array(ys, float), np.array(rows, float), family=fam).fit().params]
check("same as statsmodels", out,[30, 15, -4.249, 1.214, 0.237, 0.502])
check("check yourself", [r(math.exp(2), 2)],7.39)
check("factor for one board", r(math.exp(0.502), 2), 1.65)

finish()
