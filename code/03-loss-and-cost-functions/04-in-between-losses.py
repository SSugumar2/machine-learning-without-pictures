# Checks every number in 03-loss-and-cost-functions/04-in-between-losses.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


ERRORS = [2, -2, 3, -10]


def huber(error, limit):
    size = abs(error)
    if size <= limit:
        return 0.5 * error ** 2
    return limit * (size - 0.5 * limit)


def smooth_l1(error, limit=1.0):
    return huber(error, limit) / limit


def log_cosh(error):
    return math.log(math.cosh(error))


check("huber, limit 3", [[huber(e, 3) for e in ERRORS], sum(huber(e, 3) for e in ERRORS), sum(huber(e, 3) for e in ERRORS) / 4],[2, 2, 4.5, 25.5, 34, 8.5])
check("half squares", [0.5 * e * e for e in ERRORS],[2, 2, 4.5, 50])
check("huber gradients", [r(nudge(lambda e: huber(e, 3), e)) for e in ERRORS],[2, -2, 3, -3])
check("curve", [huber(e, 3) for e in (-6, -4, -3, -1, 0, 1, 3, 4, 6)],[13.5, 7.5, 4.5, 0.5, 0, 0.5, 4.5, 7.5, 13.5])
check("where the rules meet", [0.5 * 9, 3 * (3 - 1.5)],[4.5, 4.5])
check("limit 1 and limit 100", [huber(-10, 1), huber(-10, 100)],[9.5, 50])
check("smooth l1", [smooth_l1(e) for e in (0.5, 2, 10)],[0.125, 1.5, 9.5])
check("log-cosh", [r(log_cosh(e)) for e in (0.5, 2, 10)],[0.12, 1.325, 9.307])
check("log-cosh against simple rules", [0.5 * 0.5 ** 2, r(10 - math.log(2))],[0.125, 9.307])
check("log-cosh gradients", [r(math.tanh(e)) for e in (0.5, 2, 10)],[0.462, 0.964, 1])
check("check yourself", [huber(1, 2), huber(5, 2)],[0.5, 8])

finish()
