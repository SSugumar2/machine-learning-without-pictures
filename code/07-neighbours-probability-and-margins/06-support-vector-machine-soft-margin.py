# Checks every number in 07-neighbours-probability-and-margins/06-support-vector-machine-soft-margin.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


MINUS = {"Asha": (1, 1), "Ben": (0, 1), "Chitra": (1, 0), "Dev": (0, 0)}
PLUS = {"Esha": (3, 3), "Farid": (4, 3), "Gopal": (3, 4), "Hari": (4, 4), "Raj": (0.5, 1)}
X = list(MINUS.values()) + list(PLUS.values())
Y = [-1] * 4 + [1] * 5
NAMES = list(MINUS) + list(PLUS)


def hinge(p, y, w, b):
    return max(0, 1 - y * (w[0] * p[0] + w[1] * p[1] + b))


def objective(w, b, c):
    return 0.5 * (w[0] ** 2 + w[1] ** 2) + c * sum(hinge(p, y, w, b) for p, y in zip(X, Y))


check("raj on the old rule", 0.5 * 0.5 + 0.5 * 1 - 2,-1.25)
check("hinge of each person on the old rule", [hinge(p, y, (0.5, 0.5), -2) for p, y in zip(X, Y)],[0, 0, 0, 0, 0, 0, 0, 0, 2.25])
check("old rule cost with C 1", objective((0.5, 0.5), -2, 1),2.5)
check("hinge examples: y f = 2, 1, 0.5, 0, -0.5", [max(0, 1 - v) for v in (2, 1, 0.5, 0, -0.5)],[0, 0, 0.5, 1, 1.5])
from sklearn.svm import SVC
rows = []
for c in (0.1, 1, 100):
    m = SVC(kernel="linear", C=c).fit(X, Y)
    w, b = m.coef_[0], m.intercept_[0]
    rows.append([c, r(w[0]), r(w[1]), r(b), r(2 / math.hypot(*w)), len(m.support_), r(objective(w, b, c)), int((m.predict(X) == Y).sum())])
check("C, w1, w2, b, width, support vectors, cost, right", rows,[0.1, 0.333, 0.333, -1.333, 4.243, 7, 0.361, 8, 1, 0.308, 0.538, -1.538, 3.225, 4, 2.346, 8, 100, 0.001, 0.999, -1.999, 2.002, 4, 200.559, 8])
m = SVC(kernel="linear", C=1).fit(X, Y)
check("who are the support vectors at C 1", [NAMES[i] for i in m.support_],['Asha', 'Ben', 'Esha', 'Raj'])
check("their y times alpha", [r(a) for a in m.dual_coef_[0]],[-1, -0.269, 0.269, 1])
alphas = [abs(a) for a in m.dual_coef_[0]]
sv = [X[i] for i in m.support_]
sy = [Y[i] for i in m.support_]
dual = sum(alphas) - 0.5 * sum(alphas[i] * alphas[j] * sy[i] * sy[j] * (sv[i][0] * sv[j][0] + sv[i][1] * sv[j][1]) for i in range(len(sv)) for j in range(len(sv)))
check("dual value equals primal cost", [r(dual), r(objective(m.coef_[0], m.intercept_[0], 1))],[2.346, 2.346])
check("sum of y alpha is 0", r(sum(m.dual_coef_[0]), 6),0)
check("w from the alphas", [r(sum(m.dual_coef_[0][k] * sv[k][i] for k in range(len(sv)))) for i in range(2)],[0.308, 0.538])
check("check yourself", [max(0, 1 - 0.25), max(0, 1 - 3)],[0.75, 0])

finish()
