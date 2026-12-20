# Checks every number in 07-neighbours-probability-and-margins/08-support-vector-regression-and-multi-class-svm.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


XS = [1, 2, 3, 4, 5]
YS = [2.0, 4.0, 5.0, 4.0, 6.0]


def eps_loss(e, eps):
    return max(0, abs(e) - eps)


check("epsilon loss of errors 0.2, 0.5, 1.5 with eps 0.5", [eps_loss(e, 0.5) for e in (0.2, 0.5, 1.5)],[0, 0, 1])
from sklearn.svm import SVC, SVR, LinearSVC
rows = []
for eps in (0.1, 0.5, 1.0):
    m = SVR(kernel="linear", C=100, epsilon=eps).fit([[x] for x in XS], YS)
    rows.append([eps, r(m.coef_[0][0]), r(m.intercept_[0]), len(m.support_)])
check("eps, slope, intercept, support vectors", rows,[0.1, 0.667, 2.567, 5, 0.5, 0.667, 2.167, 5, 1, 0.5, 2.5, 2])
m = SVR(kernel="linear", C=100, epsilon=0.5).fit([[x] for x in XS], YS)
pred = m.predict([[x] for x in XS])
check("predictions with eps 0.5", [r(p) for p in pred],[2.833, 3.5, 4.167, 4.833, 5.5])
check("errors", [r(y - p) for y, p in zip(YS, pred)],[-0.833, 0.5, 0.833, -0.833, 0.5])
check("least squares line for comparison", [r(v) for v in solve([[5, 15], [15, 55]], [sum(YS), sum(x * y for x, y in zip(XS, YS))])],[1.8, 0.8])
# many classes on one line: A at 0, 1; B at 4, 5; C at 8, 9
XC = [0, 1, 4, 5, 8, 9]
YC = ["A", "A", "B", "B", "C", "C"]
check("one-vs-one midpoints A|B, B|C, A|C", [(1 + 4) / 2, (5 + 8) / 2, (1 + 8) / 2],[2.5, 6.5, 4.5])


def ovo_votes(x):
    votes = {"A": 0, "B": 0, "C": 0}
    votes["A" if x < 2.5 else "B"] += 1
    votes["B" if x < 6.5 else "C"] += 1
    votes["A" if x < 4.5 else "C"] += 1
    return votes


check("votes at 3", list(ovo_votes(3).values()),[1, 2, 0])
check("votes at 6", list(ovo_votes(6).values()),[0, 2, 1])
check("classifiers for 3, 10, 100 classes: rest, one", [[k, k * (k - 1) // 2] for k in (3, 10, 100)],[3, 3, 10, 45, 100, 4950])
ovo = SVC(kernel="linear", C=100).fit([[x] for x in XC], YC)
ovr = LinearSVC(C=100, max_iter=100000).fit([[x] for x in XC], YC)
check("scikit-learn at 3 and 6, one-vs-one", list(ovo.predict([[3], [6]])),['B', 'B'])
check("one-vs-rest has 3 rules", len(ovr.coef_),3)
check("check yourself", [eps_loss(0.3, 0.5), eps_loss(-2, 0.5), 6 * 5 // 2],[0, 1.5, 15])

finish()
