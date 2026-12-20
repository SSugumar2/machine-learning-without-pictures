# Checks every number in 22-explaining-models-automl-and-graph-networks/05-automl.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
X, y = make_classification(n_samples=300, n_features=8, n_informative=4, random_state=0)
X[:, 0] *= 100
check("search space: 3 scaling choices x 10 values of k x 2 weightings", 3 * 10 * 2,60)
rng = np.random.default_rng(0)
scalers = {"none": None, "standard": StandardScaler, "minmax": MinMaxScaler}
space = [(sn, k, wt) for sn in scalers for k in range(1, 11) for wt in ("uniform", "distance")]
tried = []
for i in rng.choice(len(space), 8, replace=False):
    sname, k, wts = space[i]
    steps = ([scalers[sname]()] if scalers[sname] else []) + [KNeighborsClassifier(k, weights=wts)]
    s_ = cross_val_score(make_pipeline(*steps), X, y, cv=5).mean()
    tried.append([sname, k, wts, r(s_, 3)])
check("8 different random tries: scaling, k, weighting, accuracy", tried, ['minmax', 3, 'distance', 0.91, 'none', 3, 'uniform', 0.623, 'none', 1, 'uniform', 0.637, 'standard', 5, 'uniform', 0.913, 'none', 9, 'distance', 0.56, 'none', 8, 'distance', 0.56, 'none', 2, 'uniform', 0.623, 'standard', 8, 'uniform', 0.9])
best = max(tried, key=lambda t: t[3])
check("best try", best,['standard', 5, 'uniform', 0.913])
allsc = {}
for sname, k, wts in space:
    steps = ([scalers[sname]()] if scalers[sname] else []) + [KNeighborsClassifier(k, weights=wts)]
    allsc[(sname, k, wts)] = r(cross_val_score(make_pipeline(*steps), X, y, cv=5).mean(), 3)
top = max(allsc, key=allsc.get)
check("trying all 60: best setting and accuracy", [*top, allsc[top]], ['standard', 10, 'distance', 0.93])
check("best accuracy for each scaling choice: none, standard, minmax", [max(v for kk, v in allsc.items() if kk[0] == sn) for sn in scalers], [0.637, 0.93, 0.923])
check("successive halving: 27 settings, keep a third, budgets 1, 3, 9, 27", [[27, 1], [9, 3], [3, 9], [1, 27]],[27, 1, 9, 3, 3, 9, 1, 27])
check("total budget used, and budget for all 27 at full size", [27 * 1 + 9 * 3 + 3 * 9 + 1 * 27, 27 * 27],[108, 729])
check("TPOT-style: population 20 for 5 generations, pipelines scored", 20 + 20 * 5,120)
check("NAS: 4 layers, each 3 widths and 3 activations: networks", (3 * 3) ** 4,6561)
check("check yourself", [81 * 1 + 27 * 3 + 9 * 9 + 3 * 27 + 1 * 81, 4 * 5 * 3],[405, 60])

finish()
