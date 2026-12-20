# Checks every number in 02-statistics-and-hypothesis-tests/02-confidence-intervals.md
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
from statsmodels.stats.proportion import proportion_confint
cups = np.array([148, 152, 149, 151, 147, 150, 153, 146, 150, 149], float)
n, m, s = len(cups), cups.mean(), cups.std(ddof=1)
check("cups: count, mean, sample spread", [n, m, r(s, 4)],[10, 149.5, 2.1731])
check("z interval with known spread 2", [r(m - 1.96 * 2 / math.sqrt(n), 3), r(m + 1.96 * 2 / math.sqrt(n), 3)],[148.26, 150.74])
tc = stats.t.ppf(0.975, n - 1)
check("t value for 9 degrees of freedom, 95 percent", r(tc, 3),2.262)
lo, hi = m - tc * s / math.sqrt(n), m + tc * s / math.sqrt(n)
check("t interval", [r(lo, 3), r(hi, 3)],[147.945, 151.055])
sl, sh = stats.t.interval(0.95, n - 1, loc=m, scale=s / math.sqrt(n))
check("same from scipy", [r(sl, 3), r(sh, 3)],[147.945, 151.055])
p = 0.45
half = 1.96 * math.sqrt(p * (1 - p) / 100)
check("45 of 100 customers: margin of error and interval", [r(half, 4), r(p - half, 4), r(p + half, 4)],[0.0975, 0.3525, 0.5475])
pl, ph = proportion_confint(45, 100, method="normal")
check("same from statsmodels", [r(pl, 4), r(ph, 4)],[0.3525, 0.5475])
check("customers needed for a margin of 0.05 (worst case p = 0.5)", [r(1.96 ** 2 * 0.25 / 0.05 ** 2, 2), math.ceil(1.96 ** 2 * 0.25 / 0.05 ** 2)],[384.16, 385])
rng = np.random.default_rng(0)
hits = 0
for _ in range(10000):
    smp = rng.normal(150, 2, 10)
    a, b = stats.t.interval(0.95, 9, loc=smp.mean(), scale=smp.std(ddof=1) / math.sqrt(10))
    hits += a <= 150 <= b
check("of 10000 intervals from new samples, how many contain the true 150", hits,9490)
check("z values for 90, 95, 99 percent", [r(stats.norm.ppf(q), 3) for q in (0.95, 0.975, 0.995)],[1.645, 1.96, 2.576])
check("check yourself", [r(1.96 * 10 / math.sqrt(100), 2), 4 * 100],[1.96, 400])

finish()
