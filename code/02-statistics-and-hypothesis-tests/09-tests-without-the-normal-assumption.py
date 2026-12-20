# Checks every number in 02-statistics-and-hypothesis-tests/09-tests-without-the-normal-assumption.md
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
A = np.array([62, 70, 68, 75, 71, 66], float)
B = np.array([58, 64, 61, 67, 60, 63, 59], float)
ranks = stats.rankdata(np.concatenate([A, B]))
check("ranks of class A, then class B, among all 13", ranks.tolist(),[5, 11, 10, 13, 12, 8, 1, 7, 4, 9, 3, 6, 2])
RA = ranks[:6].sum()
UA = RA - 6 * 7 / 2
check("rank sum of A, U for A, U for B", [RA, UA, 6 * 7 - UA],[59, 38, 4])
mw = stats.mannwhitneyu(A, B, alternative="two-sided", method="exact")
check("scipy Mann-Whitney: U and exact p", [mw.statistic, r(mw.pvalue, 4)],[38, 0.014])
before = np.array([55, 60, 52, 70, 64, 58], float)
after = np.array([60, 63, 55, 71, 70, 62], float)
d = after - before
rk = stats.rankdata(np.abs(d))
check("paired differences and ranks of their sizes", [d.tolist(), rk.tolist()],[5, 3, 3, 1, 6, 4, 5, 2.5, 2.5, 1, 6, 4])
check("Wilcoxon: sum of ranks of negative differences, and of positive", [float(rk[d < 0].sum()), float(rk[d > 0].sum())],[0, 21])
w = stats.wilcoxon(after, before)
check("scipy Wilcoxon: statistic and p", [w.statistic, r(w.pvalue, 4)],[0, 0.0312])
G = [np.array([6, 8, 7, 7.0]), np.array([9, 10, 8, 9.0]), np.array([5, 6, 7, 6.0])]
allr = stats.rankdata(np.concatenate(G))
Rs = [allr[i * 4:(i + 1) * 4].sum() for i in range(3)]
check("Kruskal-Wallis: rank sums of the three groups", Rs,[23.5, 41.5, 13])
H = 12 / (12 * 13) * sum(R * R / 4 for R in Rs) - 3 * 13
check("H before the tie correction", r(H, 4),7.9904)
kw = stats.kruskal(*G)
check("scipy Kruskal-Wallis (with tie correction): H and p", [r(kw.statistic, 4), r(kw.pvalue, 4)],[8.2799, 0.0159])
mt = stats.median_test(*G)
check("Mood median test: grand median, chi-square, p", [mt.median, r(mt.statistic, 4), r(mt.pvalue, 4)],[7, 8.9143, 0.0116])
check("table of counts above the median, then not above", mt.table.tolist(),[1, 4, 0, 3, 0, 4])
check("check yourself", [10 - 3 * 4 / 2, r(12 / (6 * 7) * (9 * 9 / 3 + 12 * 12 / 3) - 3 * 7, 3)],[4, 0.429])

finish()
