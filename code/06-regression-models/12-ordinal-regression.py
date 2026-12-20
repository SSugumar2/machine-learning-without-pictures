# Checks every number in 06-regression-models/12-ordinal-regression.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


HOURS = [1, 2, 3, 3, 4, 5, 5, 6, 7, 8]
GRADE = [0, 0, 1, 0, 1, 2, 1, 1, 2, 2]     # 0 weak, 1 fair, 2 good


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def chances(x, w, cuts):
    """Chance of each ordered class."""
    up_to = [sigmoid(cut - w * x) for cut in cuts] + [1.0]
    before = 0.0
    result = []
    for value in up_to:
        result.append(value - before)
        before = value
    return result


def cost(w, cuts):
    return -sum(math.log(chances(x, w, cuts)[y]) for x, y in zip(HOURS, GRADE)) / len(HOURS)


check("simple model: w 1, cuts 2 and 4", [[r(v) for v in chances(x, 1, (2, 4))] for x in (1, 3, 5)],[0.731, 0.222, 0.047, 0.269, 0.462, 0.269, 0.047, 0.222, 0.731])
check("up to each cut", [[r(sigmoid(c - x)) for c in (2, 4)] for x in (1, 3, 5)],[0.731, 0.953, 0.269, 0.731, 0.047, 0.269])
check("odds factor is the same at both cuts", [r((sigmoid(c - 3) / (1 - sigmoid(c - 3))) / (sigmoid(c - 4) / (1 - sigmoid(c - 4)))) for c in (2, 4)],[2.718, 2.718])
from scipy.optimize import minimize
best = minimize(lambda v: cost(v[0], (v[1], v[1] + math.exp(v[2]))), [1, 2, 0], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 10000}).x
w, c1, c2 = best[0], best[1], best[1] + math.exp(best[2])
check("fitted", [r(w, 2), r(c1, 2), r(c2, 2), r(cost(w, (c1, c2)))],[1.92, 5.74, 11, 0.469])
check("chances", [[r(v, 2) for v in chances(x, w, (c1, c2))] for x in (1, 3, 5, 8)],[0.98, 0.02, 0, 0.49, 0.5, 0.01, 0.02, 0.78, 0.2, 0, 0.01, 0.99])
check("borders in hours", [r(c1 / w, 2), r(c2 / w, 2)],[2.98, 5.72])
check("odds factor", r(math.exp(w), 2),6.84)
import numpy as np
from statsmodels.miscmodels.ordinal_model import OrderedModel
m = OrderedModel(np.array(GRADE), np.array(HOURS, float).reshape(-1, 1), distr="logit").fit(method="bfgs", disp=False)
cut = m.model.transform_threshold_params(m.params)
check("same as statsmodels", [r(m.params[0], 2), r(cut[1], 2), r(cut[2], 2)],[1.92, 5.74, 11])
check("learned numbers, 5 classes and 3 inputs", [3 + 4, 4 * 3 + 4],[7, 16])
check("check yourself", [r(0.7 - 0.2), 5 - 1],[0.5, 4])

finish()
