# Checks every number in 22-explaining-models-automl-and-graph-networks/03-shap.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import itertools
import numpy as np
import shap
from sklearn.tree import DecisionTreeRegressor


def f(X):
    X = np.atleast_2d(X)
    return 2 * X[:, 0] + X[:, 1] * X[:, 2]


x = np.array([1.0, 2.0, 3.0])
b = np.array([0.0, 0.0, 0.0])


def v(S):
    z = b.copy()
    z[list(S)] = x[list(S)]
    return float(f(z)[0])


check("value of every team", [[list(S), v(S)] for k in range(4) for S in itertools.combinations(range(3), k)],[0, 0, 2, 1, 0, 2, 0, 0, 1, 2, 0, 2, 2, 1, 2, 6, 0, 1, 2, 8])


def shapley(i, n, val):
    tot = 0.0
    others = [j for j in range(n) if j != i]
    for k in range(n):
        for S in itertools.combinations(others, k):
            wgt = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            tot += wgt * (val(S + (i,)) - val(S))
    return tot


phi = [shapley(i, 3, v) for i in range(3)]
check("Shapley values", phi,[2, 3, 3])
check("they add up to f(x) - f(baseline)", [sum(phi), v((0, 1, 2)) - v(())],[8, 8])
check("player 2's gains: joining empty, {1}, {3}, {1, 3}", [v((1,)) - v(()), v((0, 1)) - v((0,)), v((1, 2)) - v((2,)), v((0, 1, 2)) - v((0, 2))],[0, 0, 6, 6])
check("weights for those, 3 players", [r(math.factorial(k) * math.factorial(2 - k) / 6, 4) for k in (0, 1, 1, 2)],[0.3333, 0.1667, 0.1667, 0.3333])
ex = shap.explainers.Exact(f, b[None])
check("same from the shap library", [r(vv, 4) for vv in ex(x[None]).values[0]],[2, 3, 3])
rng = np.random.default_rng(0)
X = rng.uniform(0, 1, (300, 3))
y = 3 * X[:, 0] + (X[:, 1] > 0.5) * 2 + rng.normal(0, 0.05, 300)
tree = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X, y)
bg = X[:20]
xq = np.array([0.9, 0.8, 0.1])


def vt(S):
    Z = bg.copy()
    Z[:, list(S)] = xq[list(S)]
    return float(tree.predict(Z).mean())


mine = [shapley(i, 3, vt) for i in range(3)]
check("tree: Shapley values by counting all teams, background of 20 rows", [r(vv, 4) for vv in mine],[1.066, 0.9352, 0])
te = shap.TreeExplainer(tree, data=bg, feature_perturbation="interventional")
check("same from TreeExplainer", [r(vv, 4) for vv in te.shap_values(xq[None])[0]],[1.066, 0.9352, 0])
check("base value + Shapley values = prediction", [r(vt(()) + sum(mine), 4), r(float(tree.predict(xq[None])[0]), 4)],[4.6823, 4.6823])
ke = shap.KernelExplainer(f, b[None])
check("KernelExplainer on the first model", [r(vv, 3) for vv in ke.shap_values(x[None], silent=True)[0]],[2, 3, 3])
check("teams to check for 10 and 30 features", [2 ** 10, 2 ** 30],[1024, 1073741824])
check("check yourself", [r(0.5 * 4 + 0.5 * 2, 1)],3)

finish()
