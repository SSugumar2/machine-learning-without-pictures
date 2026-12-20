# Checks every number in 02-statistics-and-hypothesis-tests/07-anova.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
G = {"A": np.array([6, 8, 7, 7.0]), "B": np.array([9, 10, 8, 9.0]), "C": np.array([5, 6, 7, 6.0])}
allv = np.concatenate(list(G.values()))
gm = allv.mean()
check("group means and grand mean", [float(g.mean()) for g in G.values()] + [r(gm, 4)],[7, 9, 6, 7.3333])
ssb = sum(len(g) * (g.mean() - gm) ** 2 for g in G.values())
ssw = sum(((g - g.mean()) ** 2).sum() for g in G.values())
sst = ((allv - gm) ** 2).sum()
check("between, within and total sums of squares", [r(ssb, 4), r(ssw, 4), r(sst, 4)],[18.6667, 6, 24.6667])
msb, msw = ssb / 2, ssw / 9
F = msb / msw
check("mean squares and F", [r(msb, 4), r(msw, 4), r(F, 4)],[9.3333, 0.6667, 14])
check("p-value from the F distribution with 2 and 9", r(stats.f.sf(F, 2, 9), 5),0.00173)
check("same from scipy", [r(v, 5) for v in stats.f_oneway(*G.values())],[14, 0.00173])
check("F needed for p 0.05 with 2 and 9", r(stats.f.ppf(0.95, 2, 9), 3),4.256)
df = pd.DataFrame({"score": [7, 8, 9, 10, 5, 6, 6, 7.0], "method": list("AAAABBBB"), "time": ["am", "am", "pm", "pm"] * 2})
tab = sm.stats.anova_lm(ols("score ~ C(method) * C(time)", df).fit(), typ=2)
check("two-way ANOVA: F for method, time, and both together", [r(v, 3) for v in tab["F"][:3]],[25, 9, 1])
check("check yourself", [r(12 / 3, 1), r((6 / 2) / (18 / 12), 1)],[4, 2])

finish()
