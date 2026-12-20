# Checks every number in 03-loss-and-cost-functions/07-losses-for-unequal-classes.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def weighted(y, p, weight_yes, weight_no):
    if y == 1:
        return -weight_yes * math.log(p)
    return -weight_no * math.log(1 - p)


def focal(chance_of_truth, gamma):
    return -(1 - chance_of_truth) ** gamma * math.log(chance_of_truth)


def dice_loss(truth, pred):
    both = sum(t * p for t, p in zip(truth, pred))
    return 1 - 2 * both / (sum(truth) + sum(pred))


check("always normal: accuracy", 95 / 100,0.95)
no, yes = -math.log(0.95), -math.log(0.05)
check("loss of the lazy model", [r(no), r(yes), r((95 * no + 5 * yes) / 100)],[0.051, 2.996, 0.199])
check("share of the cost that is fraud", r(5 * yes / (95 * no + 5 * yes), 2),0.75)
check("weights", [r(100 / (2 * 95)), 100 / (2 * 5)],[0.526, 10])
check("totals of weights", [r(95 * 100 / 190), 5 * 10],[50, 50])
check("weighted lazy cost", r((95 * weighted(0, 0.05, 10, 100 / 190) + 5 * weighted(1, 0.05, 10, 100 / 190)) / 100),1.524)
half = -math.log(0.5)
check("weighted cost of always 0.5", [r(half), r(half * (95 * 100 / 190 + 50) / 100)],[0.693, 0.693])
C = (0.9, 0.6, 0.5, 0.1)
check("cross-entropy", [r(focal(c, 0)) for c in C],[0.105, 0.511, 0.693, 2.303])
check("factors, gamma 2", [r((1 - c) ** 2, 2) for c in C],[0.01, 0.16, 0.25, 0.81])
check("focal, gamma 2", [r(focal(c, 2), 4) for c in C],[0.0011, 0.0817, 0.1733, 1.8651])
check("hard against easy", [r(focal(0.1, 0) / focal(0.9, 0), 0), r(focal(0.1, 2) / focal(0.9, 2), 0)],[22, 1770])
check("95 easy ones against 5 hard ones", [r(95 * focal(0.9, 0), 2), r(5 * focal(0.1, 0), 2), r(95 * focal(0.9, 2), 2), r(5 * focal(0.1, 2), 2)],[10.01, 11.51, 0.1, 9.33])
truth = [1] * 4 + [0] * 96
pred = [1, 1, 1, 0] + [1, 1] + [0] * 94
check("dice", [sum(t * p for t, p in zip(truth, pred)), sum(truth), sum(pred), r(1 - dice_loss(truth, pred)), r(dice_loss(truth, pred))],[3, 4, 5, 0.667, 0.333])
check("accuracy of the mask", sum(t == p for t, p in zip(truth, pred)) / 100,0.97)
check("empty mask", [dice_loss(truth, [0] * 100), 96 / 100],[1, 0.96])
check("check yourself", [1000 / (2 * 20), r(1 - 2 * 5 / (10 + 5))],[25, 0.333])

finish()
