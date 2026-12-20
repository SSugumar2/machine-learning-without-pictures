# Checks every number in 04-measuring-a-model/03-roc-curve-and-auc.md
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


def roc_points(scores, labels):
    pos, neg = sum(labels), len(labels) - sum(labels)
    points, tp, fp = [(0.0, 0.0)], 0, 0
    for s, y in sorted(zip(scores, labels), reverse=True):
        if y:
            tp += 1
        else:
            fp += 1
        points.append((fp / neg, tp / pos))
    return points


def area(points):
    return sum((x2 - x1) * (y1 + y2) / 2 for (x1, y1), (x2, y2) in zip(points, points[1:]))


def pairs_won(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    won = sum(1 if p > n else 0.5 if p == n else 0 for p in pos for n in neg)
    return won, len(pos) * len(neg)


P = roc_points(SCORE, SPAM)
check("roc points", [[r(a, 2), r(b, 2)] for a, b in P],[0, 0, 0, 0.2, 0, 0.4, 0.2, 0.4, 0.2, 0.6, 0.2, 0.8, 0.4, 0.8, 0.6, 0.8, 0.6, 1, 0.8, 1, 1, 1])
check("area", r(area(P), 2),0.8)
check("pairs", [*pairs_won(SCORE, SPAM), r(pairs_won(SCORE, SPAM)[0] / 25, 2)],[20, 25, 0.8])
check("at limit 0.5: tpr and fpr", [4 / 5, 2 / 5],[0.8, 0.4])
check("perfect and random and reversed", [area(roc_points([4, 3, 2, 1], [1, 1, 0, 0])), area(roc_points([4, 3, 2, 1], [1, 0, 1, 0])), area(roc_points([4, 3, 2, 1], [0, 0, 1, 1]))],[1, 0.75, 0])
check("squared scores keep the area", r(area(roc_points([s * s for s in SCORE], SPAM)), 2),0.8)
youden = max((b - a, a, b) for a, b in P)
check("best youden", [r(v, 2) for v in youden],[0.6, 0.2, 0.8])
from sklearn.metrics import roc_auc_score
check("same as scikit-learn", r(roc_auc_score(SPAM, SCORE), 2),0.8)
check("check yourself", [3 / 4],0.75)

finish()
