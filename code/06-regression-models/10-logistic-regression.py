# Checks every number in 06-regression-models/10-logistic-regression.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


HOURS, PASSED = [1, 2, 3, 4, 5, 6], [0, 0, 1, 0, 1, 1]


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def cost(w, b):
    total = 0
    for x, y in zip(HOURS, PASSED):
        p = sigmoid(w * x + b)
        total -= y * math.log(p) + (1 - y) * math.log(1 - p)
    return total / len(HOURS)


def gradient(w, b):
    errors = [sigmoid(w * x + b) - y for x, y in zip(HOURS, PASSED)]
    n = len(HOURS)
    return sum(e * x for e, x in zip(errors, HOURS)) / n, sum(errors) / n


def fit(rate=0.1, steps=20000):
    w, b = 0.0, 0.0
    for _ in range(steps):
        grad_w, grad_b = gradient(w, b)
        w = w - rate * grad_w
        b = b - rate * grad_b
    return w, b


w, b = fit()
check("weights", [r(w), r(b)],[1.214, -4.249])
check("scores", [r(w * x + b, 2) for x in HOURS],[-3.04, -1.82, -0.61, 0.61, 1.82, 3.04])
check("chances", [r(sigmoid(w * x + b), 2) for x in HOURS],[0.05, 0.14, 0.35, 0.65, 0.86, 0.95])
check("cost", [r(cost(0, 0)), r(cost(w, b))],[0.693, 0.413])
check("border", r(-b / w, 2),3.5)
check("odds", [0.8 / 0.2, r(math.log(4)), r(0.5 / 0.5), r(0.2 / 0.8), r(math.log(0.25))],[4, 1.386, 1, 0.25, -1.386])
check("odds factor", [r(math.exp(w), 2)],3.37)
O = [sigmoid(w * x + b) / (1 - sigmoid(w * x + b)) for x in HOURS]
check("odds for each hour", [[r(o, 2) for o in O], r(O[1] / O[0], 2), r(O[4] / O[3], 2)],[0.05, 0.16, 0.54, 1.83, 6.18, 20.8, 3.37, 3.37])
check("start", [gradient(0, 0)[0], gradient(0, 0)[1], [sigmoid(0) - y for y in PASSED]],[-0.5833333333, 0, 0.5, 0.5, -0.5, 0.5, -0.5, -0.5])
g = gradient(0, 0)
check("after one step", [r(-0.1 * g[0], 4), r(-0.1 * g[1], 4), r(cost(-0.1 * g[0], -0.1 * g[1]), 3)],[0.0583, 0, 0.666])
check("start, by hand", [sum((0.5 - y) * x for x, y in zip(HOURS, PASSED))],-3.5)
check("nudge test", [r(nudge(lambda v: cost(v, b - 1), 1)), r(gradient(1, b - 1)[0])],[-1.078, -1.078])
check("turning knobs at 3.5", [[r(sigmoid(k * (x - 3.5)), 2) for x in (1, 3, 3.5, 4, 6)] for k in (1, 3)],[0.08, 0.38, 0.5, 0.62, 0.92, 0, 0.18, 0.5, 0.82, 1])
check("new student 4.5 hours", [r(sigmoid(w * 4.5 + b), 2)],0.77)
from sklearn.linear_model import LogisticRegression
m = LogisticRegression(C=1e10, tol=1e-10, max_iter=10000).fit([[x] for x in HOURS], PASSED)
check("same as scikit-learn", [r(m.coef_[0][0], 2), r(m.intercept_[0], 2)],[1.21, -4.25])
check("with the default penalty", [r(LogisticRegression().fit([[x] for x in HOURS], PASSED).coef_[0][0], 2)],0.77)
check("check yourself", [r(0.75 / 0.25), r(sigmoid(0)), r(math.exp(0.7), 2)],[3, 0.5, 2.01])
check("steps shown", [sum([0.5, 1, -1.5, 2, -2.5, -3]), [r(b - a, 2) for a, b in zip([0.05, 0.14, 0.35, 0.65, 0.86], [0.14, 0.35, 0.65, 0.86, 0.95])]], [-3.5, 0.09, 0.21, 0.3, 0.21, 0.09])

finish()
