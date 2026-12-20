# Checks every number in 02-statistics-and-hypothesis-tests/01-sampling-and-the-central-limit-theorem.md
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
people = [stats.norm.ppf((k - 0.5) / 100) for k in range(1, 101)]
check("100 people in order on the bell curve: places of persons 1, 3, 16, 50, 51, 85, 98, 100", [r(people[k - 1], 2) for k in (1, 3, 16, 50, 51, 85, 98, 100)],[-2.58, -1.96, -1.02, -0.01, 0.01, 1.02, 1.96, 2.58])
check("people between -1 and 1, and between -1.96 and 1.96", [sum(abs(z) < 1 for z in people), sum(abs(z) < 1.96 for z in people)],[68, 96])
check("share of the curve between -1 and 1, and between -1.96 and 1.96", [r(stats.norm.cdf(1) - stats.norm.cdf(-1), 4), r(stats.norm.cdf(1.96) - stats.norm.cdf(-1.96), 4)],[0.6827, 0.95])
die = np.arange(1, 7)
mu, sd = die.mean(), die.std()
check("one die: mean and spread", [mu, r(sd, 4)],[3.5, 1.7078])
check("standard error of the mean of n rolls, n = 2, 10, 30", [r(sd / math.sqrt(n), 4) for n in (2, 10, 30)],[1.2076, 0.5401, 0.3118])
rng = np.random.default_rng(0)
sim = [r(float(rng.integers(1, 7, (20000, n)).mean(1).std()), 3) for n in (2, 10, 30)]
check("spread of 20000 simulated sample means, same n", sim,[1.2, 0.541, 0.312])
wait = rng.exponential(5, (20000, 30))
check("waiting times (mean 5 minutes): skew of single times, and of means of 30", [r(float(stats.skew(wait[:, 0])), 2), r(float(stats.skew(wait.mean(1))), 2)],[2.03, 0.35])
check("skew expected for means of 30: 2 / sqrt 30", r(2 / math.sqrt(30), 2),0.37)
m30 = wait.mean(1)
check("means of 30 waits: average, spread, and 5 / sqrt 30", [r(float(m30.mean()), 2), r(float(m30.std()), 3), r(5 / math.sqrt(30), 3)],[5, 0.913, 0.913])
check("share of those means within 1.96 standard errors of 5", r(float((abs(m30 - 5) < 1.96 * 5 / math.sqrt(30)).mean()), 3),0.951)
check("check yourself", [r(10 / math.sqrt(25), 1), 4 * 4],[2, 16])

finish()
