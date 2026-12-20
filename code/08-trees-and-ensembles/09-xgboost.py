# Checks every number in 08-trees-and-ensembles/09-xgboost.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


XS = [1, 2, 3, 4]
YS = [5.0, 6.0, 15.0, 16.0]
BASE, LAM, GAMMA = 10.5, 1.0, 0.0


def leaf_weight(g, h, lam=LAM):
    return -sum(g) / (sum(h) + lam)


def score(g, h, lam=LAM):
    return sum(g) ** 2 / (sum(h) + lam)


def split_gain(g, h, i, lam=LAM, gamma=GAMMA):
    return score(g[:i], h[:i], lam) + score(g[i:], h[i:], lam) - score(g, h, lam) - gamma


g = [BASE - y for y in YS]
h = [1.0] * 4
check("start: the mean", sum(YS) / 4,10.5)
check("gradients and hessians, squared error", [g, h],[5.5, 4.5, -4.5, -5.5, 1, 1, 1, 1])
check("gain of the three cuts", [r(split_gain(g, h, i), 3) for i in (1, 2, 3)],[22.688, 66.667, 22.688])
check("leaf weights after cut at 2.5", [r(leaf_weight(g[:2], h[:2]), 4), r(leaf_weight(g[2:], h[2:]), 4)],[-3.3333, 3.3333])
check("same with lambda 0: the plain means of the residuals", [leaf_weight(g[:2], h[:2], 0), leaf_weight(g[2:], h[2:], 0)],[-5, 5])
check("predictions after one round, eta 0.3", [r(BASE + 0.3 * leaf_weight(g[:2], h[:2]), 4), r(BASE + 0.3 * leaf_weight(g[2:], h[2:]), 4)],[9.5, 11.5])
check("gain with gamma 60 and 70", [r(split_gain(g, h, 2, gamma=60)), r(split_gain(g, h, 2, gamma=70))],[6.667, -3.333])
# logistic loss: p = 0.5 everywhere at start
LY = [0, 0, 1, 1]
p = 0.5
lg = [p - y for y in LY]
lh = [p * (1 - p)] * 4
check("logistic gradients and hessians", [lg, lh],[0.5, 0.5, -0.5, -0.5, 0.25, 0.25, 0.25, 0.25])
check("logistic leaf weights after cut at 2.5, lambda 1", [r(leaf_weight(lg[:2], lh[:2]), 4), r(leaf_weight(lg[2:], lh[2:]), 4)],[-0.6667, 0.6667])
check("second order guess of the loss change for step w in a leaf", r(sum(lg[2:]) * 1.0 + 0.5 * sum(lh[2:]) * 1.0, 3),-0.75)
import numpy as np
import xgboost as xgb
d = xgb.DMatrix(np.array(XS, float).reshape(-1, 1), label=YS)
b = xgb.train({"max_depth": 1, "eta": 0.3, "lambda": 1, "base_score": 10.5, "min_child_weight": 0}, d, 1)
check("same as xgboost", [r(v, 4) for v in b.predict(d)],[9.5, 9.5, 11.5, 11.5])
b2 = xgb.train({"max_depth": 1, "eta": 0.3, "lambda": 1, "base_score": 10.5, "gamma": 70, "min_child_weight": 0}, d, 1)
check("xgboost with gamma 70 does not split", [r(v, 4) for v in b2.predict(d)],[10.5, 10.5, 10.5, 10.5])
check("one leaf, lambda 1", r(BASE + 0.3 * leaf_weight(g, h), 4),10.5)
check("check yourself", [r(-(-6) / (2 + 1), 3), r(-(-6) / (2 + 0), 3)],[2, 3])

finish()
