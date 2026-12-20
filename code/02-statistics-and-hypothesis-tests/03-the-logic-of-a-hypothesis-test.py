# Checks every number in 02-statistics-and-hypothesis-tests/03-the-logic-of-a-hypothesis-test.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


from scipy import stats
n, k = 20, 15
upper = sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n
check("chance of 15 or more heads in 20 fair flips", r(upper, 4),0.0207)
check("two-tailed p-value: also 5 or fewer", r(2 * upper, 4),0.0414)
check("same from scipy's binomial test", r(stats.binomtest(k, n, 0.5).pvalue, 4),0.0414)
check("one-tailed (more heads only)", r(stats.binomtest(k, n, 0.5, alternative="greater").pvalue, 4),0.0207)
check("in 100 fair-coin worlds, about how many give a result this extreme", r(2 * upper * 100, 1),4.1)
alpha_actual = 2 * upper
check("rule 'reject if 15 or more, or 5 or fewer': real type 1 error rate", r(alpha_actual, 4),0.0414)
power = sum(math.comb(n, j) * 0.7 ** j * 0.3 ** (n - j) for j in list(range(0, 6)) + list(range(15, 21)))
check("power if the coin really lands heads 70 percent of the time", r(power, 4),0.4164)
check("type 2 error rate then", r(1 - power, 4),0.5836)
p100 = sum(1 - stats.binom.cdf(k - 1, 100, 0.7) + stats.binom.cdf(100 - k, 100, 0.7) for k in [61])
check("with 100 flips and the rule 61 or more, or 39 or fewer: power at 70 percent", r(p100, 4),0.979)
check("that rule's type 1 error rate", r(2 * (1 - stats.binom.cdf(60, 100, 0.5)), 4),0.0352)
check("check yourself", [r(0.03 * 100, 0), r(1 - 0.8, 2)],[3, 0.2])

finish()
