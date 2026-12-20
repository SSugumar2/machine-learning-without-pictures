# Checks every number in 22-explaining-models-automl-and-graph-networks/01-feature-importance.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.ensemble import RandomForestRegressor
rng = np.random.default_rng(0)
X = rng.normal(0, 1, (500, 3))
y = 2 * X[:, 0] + 1 * X[:, 1] + rng.normal(0, 0.1, 500)       # x3 does nothing
m = LinearRegression().fit(X, y)
check("fitted slopes", [r(v, 2) for v in m.coef_],[2, 1, 0.01])


def mse(a, b):
    return float(((a - b) ** 2).mean())


base = mse(m.predict(X), y)
check("error with nothing shuffled", r(base, 4),0.0106)


def perm_imp(j, repeats=10):
    out = []
    for k in range(repeats):
        Xs = X.copy()
        Xs[:, j] = np.random.default_rng(k).permutation(Xs[:, j])
        out.append(mse(m.predict(Xs), y) - base)
    return float(np.mean(out))


mine = [perm_imp(j) for j in range(3)]
check("rise in error when each column is shuffled", [r(v, 2) for v in mine],[7.76, 1.85, 0])
check("expected rise: 2 * slope^2 * variance", [r(2 * c * c * float(X[:, j].var()), 2) for j, c in enumerate(m.coef_)],[7.71, 1.84, 0])
sk = permutation_importance(m, X, y, scoring="neg_mean_squared_error", n_repeats=10, random_state=0)
check("scikit-learn's permutation importance", [r(v, 2) for v in sk.importances_mean],[7.9, 1.86, 0])


def f(x1, x2):
    return x1 ** 2 + x1 * x2


rows = [(-1.0, 2.0), (0.0, -1.0), (1.0, 0.0), (2.0, 1.0)]
grid = [-1.0, 0.0, 1.0, 2.0]
ice = [[f(v, x2) for v in grid] for _, x2 in rows]
check("ICE lines: each row with x1 set to -1, 0, 1, 2", ice,[-1, 0, 3, 8, 2, 0, 0, 2, 1, 0, 1, 4, 0, 0, 2, 6])
pd_ = [float(np.mean([line[i] for line in ice])) for i in range(4)]
check("partial dependence: average of the ICE lines", pd_,[0.5, 0, 1.5, 5])
check("PD formula: v^2 + v * average x2", [v * v + v * 0.5 for v in grid],[0.5, 0, 1.5, 5])
Xr = rng.uniform(-2, 2, (400, 2))
rf = RandomForestRegressor(n_estimators=50, random_state=0).fit(Xr, Xr[:, 0] ** 2)
res = partial_dependence(rf, Xr, [0], grid_resolution=5)
check("grid points chosen", [r(v, 1) for v in res["grid_values"][0]], [-1.8, -0.9, 0, 0.9, 1.8])
check("forest trained on y = x1^2: partial dependence at 5 points", [r(v, 1) for v in res["average"][0]],[3.2, 0.8, 0, 0.8, 3.1])
check("check yourself", [r(2 * 3 ** 2 * 1, 1), (1 + 4) / 2],[18, 2.5])

finish()
