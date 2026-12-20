# Checks every number in 03-loss-and-cost-functions/06-categorical-cross-entropy.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


SCORES = [2.0, 1.0, 0.1]


def softmax(scores):
    top = max(scores)
    powers = [math.exp(s - top) for s in scores]
    return [p / sum(powers) for p in powers]


def cross_entropy(scores, true_class):
    top = max(scores)
    log_total = top + math.log(sum(math.exp(s - top) for s in scores))
    return log_total - scores[true_class]


e = [math.exp(s) for s in SCORES]
p = softmax(SCORES)
check("powers", [[r(v, 2) for v in e], r(sum(e), 2)],[7.39, 2.72, 1.11, 11.21])
check("softmax", [[r(v) for v in p], r(sum(p))],[0.659, 0.242, 0.099, 1])
check("loss for each true class", [r(cross_entropy(SCORES, k)) for k in range(3)],[0.417, 1.417, 2.317])
check("add 5 to every score", [r(v) for v in softmax([7, 6, 5.1])],[0.659, 0.242, 0.099])
check("double the scores", [r(v) for v in softmax([4, 2, 0.2])],[0.864, 0.117, 0.019])
g = [nudge(lambda s: cross_entropy(SCORES[:k] + [s] + SCORES[k + 1:], 0), SCORES[k]) for k in range(3)]
check("gradients, true class cat", [[r(v) for v in g], r(sum(g))],[-0.341, 0.242, 0.099, 0])
check("large scores", [[r(v) for v in softmax([1000, 999, 0])], r(cross_entropy([1000, 999, 0], 0))],[0.731, 0.269, 0, 0.313])
t = [0.9 + 0.1 / 3, 0.1 / 3, 0.1 / 3]
check("smoothed targets", [r(v) for v in t],[0.933, 0.033, 0.033])
check("smoothed loss", r(-sum(a * math.log(b) for a, b in zip(t, p))),0.514)
check("pure guessing", [r(math.log(3)), r(math.log(10)), r(math.log(1000))],[1.099, 2.303, 6.908])
check("two classes", [r(softmax([2, 0])[0]), r(1 / (1 + math.exp(-2)))],[0.881, 0.881])
check("check yourself", [r(-math.log(0.25))],1.386)

finish()
