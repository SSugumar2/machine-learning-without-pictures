# Checks every number in 06-regression-models/11-multinomial-regression.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


WEIGHT = [1, 2, 4, 3, 4, 6, 5, 7, 8]       # in units of 50 grams
KIND = [0, 0, 0, 1, 1, 1, 2, 2, 2]         # 0 lime, 1 orange, 2 mango


def softmax(scores):
    top = max(scores)
    powers = [math.exp(s - top) for s in scores]
    return [p / sum(powers) for p in powers]


def predict(x, w, b):
    return softmax([w[k] * x + b[k] for k in range(len(w))])


def cost(w, b):
    return -sum(math.log(predict(x, w, b)[y]) for x, y in zip(WEIGHT, KIND)) / len(KIND)


def gradient(w, b):
    n, K = len(WEIGHT), len(w)
    grad_w, grad_b = [0.0] * K, [0.0] * K
    for x, y in zip(WEIGHT, KIND):
        p = predict(x, w, b)
        for k in range(K):
            error = p[k] - (1 if k == y else 0)
            grad_w[k] += error * x / n
            grad_b[k] += error / n
    return grad_w, grad_b


def fit(rate=0.1, steps=60000):
    w, b = [0.0] * 3, [0.0] * 3
    for _ in range(steps):
        gw, gb = gradient(w, b)
        w = [a - rate * g for a, g in zip(w, gw)]
        b = [a - rate * g for a, g in zip(b, gb)]
    return w, b


check("start cost", r(cost([0] * 3, [0] * 3)),1.099)
gw, gb = gradient([0] * 3, [0] * 3)
check("first gradients", [[r(v) for v in gw], [r(v) for v in gb]],[0.704, 0.037, -0.741, 0, 0, 0])
check("totals of x by class", [sum(x for x, y in zip(WEIGHT, KIND) if y == k) for k in range(3)] + [sum(WEIGHT)],[7, 13, 20, 40])
w, b = fit()
check("weights", [[r(v, 2) for v in w], [r(v, 2) for v in b], r(sum(w), 2)],[-1.25, 0, 1.24, 5.04, 0.89, -5.93, 0])
check("cost", r(cost(w, b)),0.59)
check("chances", [[r(v, 2) for v in predict(x, w, b)] for x in (1, 3, 4, 5, 8)],[0.95, 0.05, 0, 0.59, 0.39, 0.02, 0.27, 0.63, 0.1, 0.07, 0.6, 0.32, 0, 0.04, 0.96])
check("scores at 4", [r(w[k] * 4 + b[k], 2) for k in range(3)],[0.06, 0.9, -0.96])
check("borders", [r((b[0] - b[1]) / (w[1] - w[0]), 2), r((b[1] - b[2]) / (w[2] - w[1]), 2)],[3.32, 5.5])
check("number of models", [3, 3 * 2 // 2, 10, 10 * 9 // 2],[3, 3, 10, 45])
from sklearn.linear_model import LogisticRegression
m = LogisticRegression(C=1e10, tol=1e-12, max_iter=100000).fit([[x] for x in WEIGHT], KIND)
check("same chances as scikit-learn", [[r(v, 2) for v in m.predict_proba([[x]])[0]] for x in (3, 4, 5)],[0.59, 0.39, 0.02, 0.27, 0.63, 0.1, 0.07, 0.6, 0.32])
check("check yourself", [5 * 4 // 2, r(math.log(4))],[10, 1.386])
check("steps shown", [r(40 / 3, 2), r((40 / 3 - 7) / 9), r((40 / 3 - 13) / 9), r((40 / 3 - 20) / 9)], [13.33, 0.704, 0.037, -0.741])

finish()
