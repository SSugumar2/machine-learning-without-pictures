# Checks every number in 02-statistics-and-hypothesis-tests/06-t-tests.md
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
cups = np.array([148, 152, 149, 151, 147, 150, 153, 146, 150, 149], float)
t1 = (cups.mean() - 150) / (cups.std(ddof=1) / math.sqrt(10))
check("one-sample t against 150: t and p", [r(t1, 4), r(2 * stats.t.sf(abs(t1), 9), 4)],[-0.7276, 0.4854])
check("same from scipy", [r(v, 4) for v in stats.ttest_1samp(cups, 150)],[-0.7276, 0.4854])
A = np.array([62, 70, 68, 75, 71, 66], float)
B = np.array([58, 64, 61, 67, 60, 63, 59], float)
check("class A and B: means and sample spreads", [r(A.mean(), 3), r(B.mean(), 3), r(A.std(ddof=1), 3), r(B.std(ddof=1), 3)],[68.667, 61.714, 4.457, 3.147])
sp2 = ((len(A) - 1) * A.var(ddof=1) + (len(B) - 1) * B.var(ddof=1)) / (len(A) + len(B) - 2)
tp = (A.mean() - B.mean()) / math.sqrt(sp2 * (1 / len(A) + 1 / len(B)))
check("pooled variance and pooled t", [r(sp2, 3), r(tp, 4)],[14.433, 3.2893])
check("scipy, equal spreads assumed: t and p", [r(v, 4) for v in stats.ttest_ind(A, B)],[3.2893, 0.0072])
va, vb = A.var(ddof=1) / len(A), B.var(ddof=1) / len(B)
tw = (A.mean() - B.mean()) / math.sqrt(va + vb)
dfw = (va + vb) ** 2 / (va ** 2 / (len(A) - 1) + vb ** 2 / (len(B) - 1))
check("Welch: t and degrees of freedom", [r(tw, 4), r(dfw, 3)],[3.198, 8.841])
check("scipy Welch: t and p", [r(v, 4) for v in stats.ttest_ind(A, B, equal_var=False)],[3.198, 0.0111])
before = np.array([55, 60, 52, 70, 64, 58], float)
after = np.array([60, 63, 55, 71, 70, 62], float)
d = after - before
check("paired: differences, their mean and spread", [d.tolist(), r(d.mean(), 3), r(d.std(ddof=1), 3)],[5, 3, 3, 1, 6, 4, 3.667, 1.751])
tpair = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
check("paired t by hand, and scipy t and p", [r(tpair, 4)] + [r(v, 4) for v in stats.ttest_rel(after, before)],[5.1288, 5.1288, 0.0037])
check("if wrongly treated as two independent groups: p", r(stats.ttest_ind(after, before).pvalue, 4),0.3357)
check("check yourself", [r(2 / (4 / math.sqrt(16)), 1), 16 - 1],[2, 15])

finish()
