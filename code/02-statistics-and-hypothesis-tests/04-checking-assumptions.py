# Checks every number in 02-statistics-and-hypothesis-tests/04-checking-assumptions.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
from scipy import stats
rng = np.random.default_rng(1)
normal = rng.normal(150, 2, 40)
skewed = rng.exponential(5, 40)
check("Shapiro-Wilk p-values: bell-shaped sample, skewed sample", [r(stats.shapiro(normal).pvalue, 4), stats.shapiro(skewed).pvalue < 0.0001],[0.2489, True])
eight = np.array([3.1, 4.0, 4.4, 5.0, 5.2, 5.9, 6.3, 7.9])
q = [stats.norm.ppf((i - 0.375) / (8 + 0.25)) for i in range(1, 9)]
check("Q-Q points: expected place on the bell curve for each of 8 sorted values", [r(v, 3) for v in q],[-1.434, -0.852, -0.473, -0.153, 0.153, 0.473, 0.852, 1.434])
slope, inter, rv, _, _ = stats.linregress(q, eight)
check("line through the Q-Q points: slope, intercept, correlation", [r(slope, 3), r(inter, 3), r(rv, 4)],[1.581, 5.225, 0.9884])
check("sample mean and spread, for comparison", [r(eight.mean(), 3), r(eight.std(ddof=1), 3)],[5.225, 1.489])
g1 = np.array([10.0, 12, 11, 13, 9])
g2 = np.array([5.0, 15, 8, 20, 2])


def levene_by_hand(*gs):
    devs = [np.abs(g - np.median(g)) for g in gs]
    allv = np.concatenate(devs)
    k, N = len(gs), len(allv)
    ssb = sum(len(d) * (d.mean() - allv.mean()) ** 2 for d in devs)
    ssw = sum(((d - d.mean()) ** 2).sum() for d in devs)
    return (ssb / (k - 1)) / (ssw / (N - k)), [d.tolist() for d in devs]


W, devs = levene_by_hand(g1, g2)
check("distances from each group's median", devs,[1, 1, 0, 2, 2, 3, 7, 0, 12, 6])
check("Levene statistic by hand, and from scipy", [r(W, 4), r(stats.levene(g1, g2).statistic, 4)],[4.6095, 4.6095])
check("Levene p-value", r(stats.levene(g1, g2).pvalue, 4),0.0641)
check("check yourself", [r(stats.norm.ppf(0.5), 1)],0)

finish()
