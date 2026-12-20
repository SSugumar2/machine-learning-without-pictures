# Checks every number in 02-statistics-and-hypothesis-tests/05-tests-for-means-and-proportions.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
z = (149.5 - 150) / (2 / math.sqrt(10))
check("one-sample z: cups mean 149.5, n 10, known spread 2, target 150", r(z, 4),-0.7906)
check("two-tailed p-value", r(2 * stats.norm.cdf(-abs(z)), 4),0.4292)
z1 = (0.45 - 0.5) / math.sqrt(0.5 * 0.5 / 100)
check("one proportion: 45 of 100 against half", [r(z1, 4), r(2 * stats.norm.cdf(-abs(z1)), 4)],[-1, 0.3173])
check("same from statsmodels (null spread)", [r(v, 4) for v in proportions_ztest(45, 100, 0.5, prop_var=0.5)],[-1, 0.3173])
pa, pb = 0.45, 0.30
pool = (45 + 30) / 200
z2 = (pa - pb) / math.sqrt(pool * (1 - pool) * (1 / 100 + 1 / 100))
check("two proportions: shop A 45 of 100, shop B 30 of 100: pooled share, z, p", [pool, r(z2, 4), r(2 * stats.norm.cdf(-abs(z2)), 4)],[0.375, 2.1909, 0.0285])
check("same from statsmodels", [r(v, 4) for v in proportions_ztest([45, 30], [100, 100])],[2.1909, 0.0285])
check("one-tailed (A higher than B)", r(stats.norm.sf(z2), 4),0.0142)
check("check yourself", [r((52 - 50) / (10 / math.sqrt(100)), 1), r((0.6 - 0.5) / math.sqrt(0.25 / 100), 1)],[2, 2])

finish()
