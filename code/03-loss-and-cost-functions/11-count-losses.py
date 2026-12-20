# Checks every number in 03-loss-and-cost-functions/11-count-losses.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def poisson_loss(y, m):
    return m - y * math.log(m)


def poisson_deviance(y, m):
    part = y * math.log(y / m) if y > 0 else 0
    return 2 * (part - (y - m))


def poisson_chance(y, m):
    return math.exp(-m) * m ** y / math.factorial(y)


def negative_binomial_chance(y, m, extra):
    k = 1 / extra
    ways = math.exp(math.lgamma(y + k) - math.lgamma(k) - math.lgamma(y + 1))
    return ways * (k / (k + m)) ** k * (m / (k + m)) ** y


check("loss for y 3", [r(poisson_loss(3, m)) for m in (1, 2, 3, 4, 5)],[1, -0.079, -0.296, -0.159, 0.172])
check("slopes for y 3", [r(1 - 3 / m, 2) for m in (1, 2, 3, 4, 5)],[-2, -0.5, 0, 0.25, 0.4])
check("nudge", r(nudge(lambda m: poisson_loss(3, m), 2), 2),-0.5)
check("same error of 2, small and large counts", [(4 - 2) ** 2, (104 - 102) ** 2, r(poisson_deviance(4, 2)), r(poisson_deviance(104, 102))],[4, 4, 1.545, 0.039])
check("gradient for the score", [r(nudge(lambda z: poisson_loss(3, math.exp(z)), z)) for z in (0, 1, math.log(3))],[-2, -0.282, 0])
check("e to the 1 minus 3", r(math.e - 3),-0.282)
DAYS = [1, 0, 2, 9, 3]
mean = sum(DAYS) / 5
check("counts: mean and variance", [mean, sum((v - mean) ** 2 for v in DAYS) / 5],[3, 10])
check("variance with extra 0.5", [3 + 0.5 * 9],7.5)
check("chance of 9 or more", [r(1 - sum(poisson_chance(k, 3) for k in range(9)), 4), r(1 - sum(negative_binomial_chance(k, 3, 0.5) for k in range(9)), 4)],[0.0038, 0.0464])
check("chance of exactly 9", [r(poisson_chance(9, 3), 4), r(negative_binomial_chance(9, 3, 0.5), 4)],[0.0027, 0.0161])
check("cost of the 9", [r(-math.log(poisson_chance(9, 3)), 2), r(-math.log(negative_binomial_chance(9, 3, 0.5)), 2)],[5.91, 4.13])
check("average cost over the days", [r(-sum(math.log(poisson_chance(v, 3)) for v in DAYS) / 5, 2), r(-sum(math.log(negative_binomial_chance(v, 3, 0.5)) for v in DAYS) / 5, 2)],[2.76, 2.27])
from scipy import stats
check("same as scipy", [r(stats.nbinom.pmf(9, 2, 2 / 5), 4)],0.0161)
check("check yourself", [4 + 0.25 * 16],8)

finish()
