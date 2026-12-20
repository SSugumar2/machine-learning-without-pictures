# Checks every number in 09-clustering-reduction-and-patterns/05-gaussian-mixture-and-the-em-algorithm.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


X = [1, 2, 3, 6, 8, 9]


def normal(x, m, v):
    return math.exp(-(x - m) ** 2 / (2 * v)) / math.sqrt(2 * math.pi * v)


def e_step(params):
    out = []
    for x in X:
        parts = [w * normal(x, m, v) for w, m, v in params]
        out.append([p / sum(parts) for p in parts])
    return out


def m_step(resp):
    params = []
    for k in range(2):
        nk = sum(rr[k] for rr in resp)
        m = sum(rr[k] * x for rr, x in zip(resp, X)) / nk
        v = sum(rr[k] * (x - m) ** 2 for rr, x in zip(resp, X)) / nk
        params.append((nk / len(X), m, v))
    return params


def log_likelihood(params):
    return sum(math.log(sum(w * normal(x, m, v) for w, m, v in params)) for x in X)


start = [(0.5, 2.0, 4.0), (0.5, 9.0, 4.0)]
resp = e_step(start)
check("round 1: chance each point belongs to group 1", [r(rr[0]) for rr in resp],[1, 0.998, 0.988, 0.294, 0.012, 0.002])
p1 = m_step(resp)
check("round 1: weights", [r(w) for w, m, v in p1],[0.549, 0.451])
check("round 1: means", [r(m) for w, m, v in p1],[2.381, 7.818])
check("round 1: variances", [r(v) for w, m, v in p1],[2.056, 1.53])
params, lls = start, [log_likelihood(start)]
for _ in range(100):
    params = m_step(e_step(params))
    lls.append(log_likelihood(params))
check("log likelihood: start, after 1, 2, 3 rounds, at the end", [r(v) for v in lls[:4] + [lls[-1]]],[-14.953, -13.439, -12.976, -12.728, -12.726])
check("never falls", all(b >= a - 1e-12 for a, b in zip(lls, lls[1:])),True)
check("final weights, means, variances", [[r(w), r(m), r(v)] for w, m, v in params],[0.5, 2, 0.667, 0.5, 7.665, 1.565])
check("final chance of group 1 for each point", [r(rr[0]) for rr in e_step(params)],[1, 1, 0.999, 0, 0, 0])
from sklearn.mixture import GaussianMixture
import numpy as np
g = GaussianMixture(2, means_init=[[2], [9]], precisions_init=[[[0.25]], [[0.25]]], weights_init=[0.5, 0.5], tol=1e-12, max_iter=1000, reg_covar=0).fit(np.array(X, float).reshape(-1, 1))
check("same as scikit-learn: means", sorted(r(v) for v in g.means_.ravel()),[2, 7.665])
check("hard labels from the mixture", [int(rr[1] > 0.5) for rr in e_step(params)],[0, 0, 0, 1, 1, 1])
check("check yourself", [r(0.3 / (0.3 + 0.1)), r((0.75 * 2 + 0.25 * 6) / (0.75 + 0.25))],[0.75, 3])

finish()
