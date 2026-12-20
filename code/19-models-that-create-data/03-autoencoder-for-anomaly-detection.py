# Checks every number in 19-models-that-create-data/03-autoencoder-for-anomaly-detection.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
rng = np.random.default_rng(1)
# normal machines: two sensors that move together
t = rng.normal(0, 1, 500)
NORMAL = np.column_stack([t, 2 * t]) + rng.normal(0, 0.1, (500, 2))
mean = NORMAL.mean(0)
direction = np.linalg.eigh(np.cov((NORMAL - mean).T))[1][:, -1]


def error(x):
    c = x - mean
    rebuilt = (c @ direction) * direction
    return float(((c - rebuilt) ** 2).sum())


errs = np.array([error(x) for x in NORMAL])
check("training errors: mean, spread, largest", [r(errs.mean(), 4), r(errs.std(), 4), r(errs.max(), 4)],[0.011, 0.0166, 0.119])
limit_sd = errs.mean() + 3 * errs.std()
limit_q = float(np.quantile(errs, 0.99))
check("limits: mean + 3 spreads, 99th percentile", [r(limit_sd, 4), r(limit_q, 4)],[0.0609, 0.0869])
NEW = np.array([[1.0, 2.05], [-0.5, -1.0], [1.0, -2.0], [3.0, 6.1], [0.0, 1.0]])
check("errors of five new readings", [r(error(x), 4) for x in NEW],[0.0001, 0, 3.1809, 0.0001, 0.1947])
check("flagged with mean + 3 spreads", [error(x) > limit_sd for x in NEW],[False, False, True, False, True])
check("share of normal readings flagged by each limit", [r(float((errs > limit_sd).mean()), 3), r(float((errs > limit_q).mean()), 3)],[0.02, 0.01])
check("check yourself", [r(0.02 + 3 * 0.01, 2)],0.05)

finish()
