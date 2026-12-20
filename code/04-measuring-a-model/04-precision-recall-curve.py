# Checks every number in 04-measuring-a-model/04-precision-recall-curve.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


SCORE = [0.95, 0.85, 0.80, 0.70, 0.60, 0.55, 0.40, 0.30, 0.20, 0.10]
SPAM = [1, 1, 0, 1, 1, 0, 0, 1, 0, 0]


def pr_points(scores, labels):
    pos = sum(labels)
    points, tp, seen = [], 0, 0
    for s, y in sorted(zip(scores, labels), reverse=True):
        seen += 1
        tp += y
        points.append((tp / pos, tp / seen))
    return points


def average_precision(scores, labels):
    total, tp, seen = 0.0, 0, 0
    for s, y in sorted(zip(scores, labels), reverse=True):
        seen += 1
        if y:
            tp += 1
            total += tp / seen
    return total / sum(labels)


def brier(probabilities, labels):
    return sum((p - y) ** 2 for p, y in zip(probabilities, labels)) / len(labels)


def log_loss(probabilities, labels):
    return -sum(math.log(p) if y else math.log(1 - p) for p, y in zip(probabilities, labels)) / len(labels)


check("pr points", [[r(a, 2), r(b, 2)] for a, b in pr_points(SCORE, SPAM)],[0.2, 1, 0.4, 1, 0.4, 0.67, 0.6, 0.75, 0.8, 0.8, 0.8, 0.67, 0.8, 0.57, 1, 0.62, 1, 0.56, 1, 0.5])
check("precision at each found spam", [1 / 1, 2 / 2, 3 / 4, 4 / 5, 5 / 8],[1, 1, 0.75, 0.8, 0.625])
check("average precision", r(average_precision(SCORE, SPAM), 3),0.835)
import random
rng = random.Random(4)
big_s = SCORE + [rng.uniform(0, 0.62) for _ in range(90)]
big_y = SPAM + [0] * 90
from sklearn.metrics import average_precision_score, roc_auc_score
check("many normal emails: roc auc and ap", [r(roc_auc_score(big_y, big_s), 2), r(average_precision(big_s, big_y), 2)],[0.89, 0.7])
check("baseline of ap", [5 / 10, 5 / 100],[0.5, 0.05])
check("same ap as scikit-learn", [r(average_precision_score(SPAM, SCORE), 3), r(average_precision_score(big_y, big_s), 2)],[0.835, 0.7])
check("brier and log loss", [r(brier(SCORE, SPAM), 3), r(log_loss(SCORE, SPAM), 3)],[0.192, 0.553])
HIGH = [s for s, y in zip(SCORE, SPAM) if s >= 0.5]
check("bin 0.5 to 1: mean score and share spam", [r(sum(HIGH) / 6, 3), 4 / 6],[0.742, 0.6666666667])
check("bin 0 to 0.5: mean score and share spam", [r(sum([0.4, 0.3, 0.2, 0.1]) / 4, 3), 1 / 4],[0.25, 0.25])
check("check yourself", [(1 + 2 / 3) / 2],0.8333333333)

finish()
