# Checks every number in 04-measuring-a-model/02-confusion-matrix-metrics.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


TP, FN, FP, TN = 15, 5, 10, 70           # 20 spam and 80 normal emails


def scores(tp, fn, fp, tn):
    n = tp + fn + fp + tn
    accuracy = (tp + tn) / n
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    balanced = (recall + specificity) / 2
    return accuracy, precision, recall, specificity, f1, balanced


def f_beta(precision, recall, beta):
    return (1 + beta ** 2) * precision * recall / (beta ** 2 * precision + recall)


def kappa(tp, fn, fp, tn):
    n = tp + fn + fp + tn
    seen = (tp + tn) / n
    chance = ((tp + fp) / n) * ((tp + fn) / n) + ((fn + tn) / n) * ((fp + tn) / n)
    return (seen - chance) / (1 - chance)


def mcc(tp, fn, fp, tn):
    top = tp * tn - fp * fn
    return top / math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))


s = scores(TP, FN, FP, TN)
check("six scores", [r(v, 3) for v in s],[0.85, 0.6, 0.75, 0.875, 0.667, 0.812])
check("f2 and f half", [r(f_beta(s[1], s[2], 2), 3), r(f_beta(s[1], s[2], 0.5), 3)],[0.714, 0.625])
check("kappa parts", [0.85, r(0.25 * 0.2 + 0.75 * 0.8, 3), r(kappa(TP, FN, FP, TN), 3)],[0.85, 0.65, 0.571])
check("mcc", [15 * 70 - 10 * 5, r(mcc(TP, FN, FP, TN), 3)],[1000, 0.577])
lazy = (0, 20, 0, 80)
check("lazy model: accuracy, recall, balanced", [scores(*lazy)[0], scores(*lazy)[2], scores(*lazy)[5]],[0.8, 0, 0.5])
check("lazy model kappa", r(kappa(*lazy), 3),0)
check("f1 against the plain average", [r(2 * 0.9 * 0.1 / 1.0, 2), (0.9 + 0.1) / 2],[0.18, 0.5])
from sklearn.metrics import cohen_kappa_score, matthews_corrcoef
truth = [1] * 20 + [0] * 80
guess = [1] * 15 + [0] * 5 + [1] * 10 + [0] * 70
check("same as scikit-learn", [r(cohen_kappa_score(truth, guess), 3), r(matthews_corrcoef(truth, guess), 3)],[0.571, 0.577])
check("check yourself", [r(8 / 10, 2), r(8 / 16, 2), r(2 * 0.8 * 0.5 / 1.3, 3)],[0.8, 0.5, 0.615])

finish()
