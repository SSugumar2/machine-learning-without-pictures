# Checks every number in 06-regression-models/15-negative-binomial-and-zero-inflated-regression.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


WEEKDAY, WEEKEND = [1, 0, 2, 9, 3], [4, 0, 12, 3, 11]


def poisson_chance(y, mean):
    return math.exp(-mean) * mean ** y / math.factorial(y)


def negative_binomial_chance(y, mean, extra):
    k = 1 / extra
    ways = math.exp(math.lgamma(y + k) - math.lgamma(k) - math.lgamma(y + 1))
    return ways * (k / (k + mean)) ** k * (mean / (k + mean)) ** y


def zero_inflated_chance(y, never, mean):
    """never: the share of cases that can only give zero."""
    chance = (1 - never) * poisson_chance(y, mean)
    return never + chance if y == 0 else chance


mean = lambda v: sum(v) / len(v)
var = lambda v: sum((a - mean(v)) ** 2 for a in v) / len(v)
check("means and variances", [mean(WEEKDAY), var(WEEKDAY), mean(WEEKEND), var(WEEKEND)],[3, 10, 6, 22])
check("weights", [r(math.log(3), 3), r(math.log(6 / 3), 3), 2],[1.099, 0.693, 2])
spread = sum((y - 3) ** 2 / 3 for y in WEEKDAY) + sum((y - 6) ** 2 / 6 for y in WEEKEND)
check("spread check", [r(spread, 2), r(spread / 8, 2)],[35, 4.38])
def total(extra):
    return sum(math.log(negative_binomial_chance(y, 3, extra)) for y in WEEKDAY) + sum(math.log(negative_binomial_chance(y, 6, extra)) for y in WEEKEND)
best = max((k / 1000 for k in range(10, 3000)), key=total)
check("best extra", r(best, 2),0.8)
poi = sum(math.log(poisson_chance(y, 3)) for y in WEEKDAY) + sum(math.log(poisson_chance(y, 6)) for y in WEEKEND)
check("log-likelihoods", [r(poi, 2), r(total(best), 2)],[-32.51, -25.54])
check("aic", [r(2 * 2 - 2 * poi, 1), r(2 * 3 - 2 * total(best), 1)],[69, 57.1])
check("variances with this extra", [r(3 + best * 9, 1), r(6 + best * 36, 1)],[10.2, 34.8])
sp, sn = math.sqrt(1 / 15 + 1 / 30), math.sqrt((1 / 3 + best) / 5 + (1 / 6 + best) / 5)
ln2 = math.log(2)
check("standard errors", [r(sp, 3), r(sn, 3)],[0.316, 0.648])
check("z values", [r(ln2 / sp, 2), r(ln2 / sn, 2)],[2.19, 1.07])
check("ranges for the factor", [[r(math.exp(ln2 - 1.96 * s), 2), r(math.exp(ln2 + 1.96 * s), 2)] for s in (sp, sn)],[1.08, 3.72, 0.56, 7.13])
check("zero-inflated, never 0.5, mean 3", [r(zero_inflated_chance(k, 0.5, 3)) for k in range(5)],[0.525, 0.075, 0.112, 0.112, 0.084])
check("its mean, and poisson with that mean", [0.5 * 3, [r(poisson_chance(k, 1.5)) for k in range(5)]],[1.5, 0.223, 0.335, 0.251, 0.126, 0.047])
check("two kinds of zeros", [0.5, r(0.5 * math.exp(-3)), r(0.5 * math.exp(-3) / zero_inflated_chance(0, 0.5, 3), 2)],[0.5, 0.025, 0.05])


def fit_zero_inflated(zero_share, average, rounds=200):
    """Find both numbers from the share of zeros and the mean."""
    m = average / (1 - zero_share)
    for _ in range(rounds):
        m = average * (1 - math.exp(-m)) / (1 - zero_share)
    return 1 - average / m, m


check("back from the data", [r(v) for v in fit_zero_inflated(zero_inflated_chance(0, 0.5, 3), 1.5)],[0.5, 3])
import numpy as np
import statsmodels.api as sm
Xs = sm.add_constant(np.array([0.0] * 5 + [1.0] * 5))
ys = np.array(WEEKDAY + WEEKEND, float)
nb = sm.NegativeBinomial(ys, Xs).fit(disp=False, maxiter=500)
check("statsmodels", [r(nb.params[1]), r(nb.params[2], 2), r(sm.Poisson(ys, Xs).fit(disp=False).bse[1], 3)],[0.693, 0.8, 0.316])
check("statsmodels error for the weekend", r(nb.bse[1], 2),0.65)
check("check yourself", [5 + 0.4 * 25, r(0.3 + 0.7 * math.exp(-2), 3)],[15, 0.395])
check("poisson zeros for mean 0.5", r(math.exp(-0.5), 2), 0.61)

finish()
