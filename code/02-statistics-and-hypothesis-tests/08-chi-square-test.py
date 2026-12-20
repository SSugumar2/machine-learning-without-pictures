# Checks every number in 02-statistics-and-hypothesis-tests/08-chi-square-test.md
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
obs = np.array([[30, 20], [15, 35]], float)
rows, cols, N = obs.sum(1), obs.sum(0), obs.sum()
exp = np.outer(rows, cols) / N
check("expected counts if tea type and time are unrelated", exp.tolist(),[22.5, 27.5, 22.5, 27.5])
chi = float(((obs - exp) ** 2 / exp).sum())
check("chi-square, degrees of freedom, p", [r(chi, 4), 1, r(stats.chi2.sf(chi, 1), 5)],[9.0909, 1, 0.00257])
c, p, dof, _ = stats.chi2_contingency(obs, correction=False)
check("same from scipy", [r(c, 4), dof, r(p, 5)],[9.0909, 1, 0.00257])
c2, p2, _, _ = stats.chi2_contingency(obs)
check("with Yates' correction (scipy's default for 2 by 2)", [r(c2, 4), r(p2, 5)],[7.9192, 0.00489])
rolls = np.array([8, 12, 9, 11, 6, 14], float)
gof = float(((rolls - 10) ** 2 / 10).sum())
check("die rolled 60 times: chi-square, p", [r(gof, 4), r(stats.chi2.sf(gof, 5), 4)],[4.2, 0.521])
check("same from scipy", [r(v, 4) for v in stats.chisquare(rolls)],[4.2, 0.521])
check("value needed for p 0.05 with 1 and with 5 degrees of freedom", [r(stats.chi2.ppf(0.95, 1), 3), r(stats.chi2.ppf(0.95, 5), 3)],[3.841, 11.07])
check("check yourself", [r((40 * 60) / 100, 1), (3 - 1) * (4 - 1)],[24, 6])

finish()
