# Checks every number in 08-trees-and-ensembles/11-voting-and-averaging.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


A = [0.9, 0.4, 0.6, 0.3]
B = [0.6, 0.45, 0.2, 0.45]
C = [0.7, 0.9, 0.4, 0.8]


def hard(*models):
    return [int(sum(m[i] > 0.5 for m in models) > len(models) / 2) for i in range(len(models[0]))]


def soft(*models, weights=None):
    weights = weights or [1] * len(models)
    return [sum(w * m[i] for w, m in zip(weights, models)) / sum(weights) for i in range(len(models[0]))]


check("each model says yes?", [[int(v > 0.5) for v in m] for m in (A, B, C)],[1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1])
check("hard vote", hard(A, B, C),[1, 0, 0, 0])
check("soft average", [r(v) for v in soft(A, B, C)],[0.733, 0.583, 0.4, 0.517])
check("soft vote", [int(v > 0.5) for v in soft(A, B, C)],[1, 1, 0, 1])
check("weighted 2, 1, 1", [r(v) for v in soft(A, B, C, weights=[2, 1, 1])],[0.775, 0.537, 0.45, 0.463])
check("weighted vote", [int(v > 0.5) for v in soft(A, B, C, weights=[2, 1, 1])],[1, 1, 0, 0])
from scipy.stats import binom


def majority(n, p):
    return 1 - binom.cdf(n // 2, n, p)


check("majority right, independent, p 0.7: 1, 3, 5, 25 models", [r(majority(n, 0.7)) for n in (1, 3, 5, 25)],[0.7, 0.784, 0.837, 0.983])
check("majority right, p 0.4: 3 and 25 models", [r(majority(3, 0.4)), r(majority(25, 0.4))],[0.352, 0.154])
check("3 models at 0.7 by hand", r(0.7 ** 3 + 3 * 0.7 ** 2 * 0.3),0.784)
check("averaging numbers: 10, 12, 17", r((10 + 12 + 17) / 3),13)
check("variance of an average of 3, rho 0.9 and 0", [r(0.9 + 0.1 / 3), r(1 / 3)],[0.933, 0.333])
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
X = [[1], [2], [3], [4], [5], [6], [7], [8]]
y = [0, 0, 0, 1, 0, 1, 1, 1]
ms = [("lr", LogisticRegression()), ("nb", GaussianNB()), ("tree", DecisionTreeClassifier(max_depth=1))]
v = VotingClassifier(ms, voting="soft").fit(X, y)
by_hand = sum(m.predict_proba([[4.5]])[0][1] for m in v.estimators_) / 3
check("soft vote at 4.5 by hand and by scikit-learn", [r(by_hand), r(v.predict_proba([[4.5]])[0][1])],[0.6, 0.6])
check("check yourself", [hard([0.6], [0.6], [0.1])[0], int(soft([0.6], [0.6], [0.1])[0] > 0.5)],[1, 0])

finish()
