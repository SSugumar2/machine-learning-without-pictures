# Checks every number in 01-data-preparation/06-changing-the-shape-of-a-column.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


INCOME = [20, 25, 30, 35, 40, 60, 200]       # thousands per month


def skew(v):
    n = len(v)
    m = sum(v) / n
    sd = math.sqrt(sum((a - m) ** 2 for a in v) / n)
    return sum((a - m) ** 3 for a in v) / n / sd ** 3


def box_cox(v, lam):
    if lam == 0:
        return [math.log(a) for a in v]
    return [(a ** lam - 1) / lam for a in v]


def yeo_johnson(a, lam):
    if a >= 0:
        return math.log(a + 1) if lam == 0 else ((a + 1) ** lam - 1) / lam
    return -math.log(1 - a) if lam == 2 else -((1 - a) ** (2 - lam) - 1) / (2 - lam)


check("skew raw, sqrt, log", [r(skew(INCOME), 2), r(skew([math.sqrt(a) for a in INCOME]), 2), r(skew([math.log(a) for a in INCOME]), 2)],[1.88, 1.65, 1.24])
check("log values", [r(math.log(a), 2) for a in INCOME],[3, 3.22, 3.4, 3.56, 3.69, 4.09, 5.3])
check("gaps before and after log", [[25 - 20, 200 - 60], [r(math.log(25) - math.log(20), 2), r(math.log(200) - math.log(60), 2)]],[5, 140, 0.22, 1.2])
check("same ratio, same gap", [r(math.log(40) - math.log(20), 3), r(math.log(400) - math.log(200), 3)],[0.693, 0.693])
check("log of 1 plus x for zero", [math.log(1 + 0), r(math.log(1 + 9), 3)],[0, 2.303])
from scipy import stats
lam = stats.boxcox(INCOME)[1]
check("box-cox lambda found", r(lam, 2),-0.92)
check("box-cox skew", r(skew(box_cox(INCOME, lam)), 2),0.23)
check("box-cox lambda 1, 0.5, 0 at 25", [box_cox([25], 1)[0], box_cox([25], 0.5)[0], r(box_cox([25], 0)[0], 3)],[24, 8, 3.219])
check("yeo-johnson with negatives, lambda 0.5", [r(yeo_johnson(a, 0.5), 3) for a in (-3, 0, 3, 8)],[-4.667, 0, 2, 4])
check("back from log", r(math.exp(math.log(35)), 3),35)
check("mean on log scale, back again", [r(math.exp(sum(math.log(a) for a in INCOME) / 7), 1), r(sum(INCOME) / 7, 1)],[42.5, 58.6])
check("check yourself", [r(math.log10(1000) - math.log10(100), 1), (math.sqrt(9) - 1) / 0.5], [1, 4])
check("box-cox near lambda 0 is the log", [r((25 ** 0.001 - 1) / 0.001, 3), r(math.log(25), 3)], [3.224, 3.219])

finish()
