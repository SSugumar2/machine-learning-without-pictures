# Checks every number in 03-loss-and-cost-functions/08-margin-losses.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def hinge(y, score):
    return max(0, 1 - y * score)


def squared_hinge(y, score):
    return hinge(y, score) ** 2


def multiclass_hinge(scores, true_class):
    total = 0
    for k, s in enumerate(scores):
        if k != true_class:
            total += max(0, 1 + s - scores[true_class])
    return total


CASES = [(1, 2), (1, 0.4), (-1, 0.5), (-1, -3)]
check("margins", [y * s for y, s in CASES],[2, 0.4, -0.5, 3])
check("hinge", [[hinge(y, s) for y, s in CASES], r(sum(hinge(y, s) for y, s in CASES) / 4)],[0, 0.6, 1.5, 0, 0.525])
check("squared hinge", [r(squared_hinge(y, s), 2) for y, s in CASES],[0, 0.36, 2.25, 0])
M = (-2, -1, 0, 0.5, 1, 2)
check("hinge curve", [hinge(1, m) for m in M],[3, 2, 1, 0.5, 0, 0])
check("wrong or right curve", [1 if m <= 0 else 0 for m in M],[1, 1, 1, 0, 0, 0])
check("logistic curve", [r(math.log(1 + math.exp(-m))) for m in M],[2.127, 1.313, 0.693, 0.474, 0.313, 0.127])
check("gradients for the score", [r(nudge(lambda s: hinge(y, s), s)) for y, s in CASES],[0, -1, 1, 0])
check("squared hinge gradients", [r(nudge(lambda s: squared_hinge(y, s), s), 2) for y, s in CASES],[0, -1.2, 3, 0])
check("many classes", [multiclass_hinge([3, 2.5, 1], 0), multiclass_hinge([3, 2.5, 1], 1)],[0.5, 1.5])
check("check yourself", [hinge(-1, -0.2), hinge(1, 5)],[0.8, 0])

finish()
