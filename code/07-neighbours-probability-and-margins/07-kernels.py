# Checks every number in 07-neighbours-probability-and-margins/07-kernels.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


X1, Z1 = (1, 2), (3, 1)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def phi(a):
    return (a[0] ** 2, math.sqrt(2) * a[0] * a[1], a[1] ** 2)


def rbf(a, b, gamma):
    return math.exp(-gamma * math.dist(a, b) ** 2)


check("linear kernel", dot(X1, Z1),5)
check("polynomial kernel (x.z)^2", dot(X1, Z1) ** 2,25)
check("phi of x and of z", [[r(v) for v in phi(X1)], [r(v) for v in phi(Z1)]],[1, 2.828, 4, 9, 4.243, 1])
check("dot of the phis", r(dot(phi(X1), phi(Z1))),25)
check("poly with c 1, degree 2", (dot(X1, Z1) + 1) ** 2,36)
check("squared distance", math.dist(X1, Z1) ** 2,5.0)
check("rbf with gamma 0.1, 0.5, 2", [r(rbf(X1, Z1, g), 5) for g in (0.1, 0.5, 2)],[0.60653, 0.08208, 5e-05])
check("rbf of a point with itself", rbf(X1, X1, 1),1)
check("sigmoid kernel gamma 0.1", r(math.tanh(0.1 * dot(X1, Z1))),0.462)
check("features of degree 3 poly in 10 columns", math.comb(10 + 3, 3),286)
# one line of people; + stand in the middle
XS = [-3, -2, -1, 0, 1, 2, 3]
YS = [-1, -1, 1, 1, 1, -1, -1]
check("after x -> x squared", [x * x for x in XS],[9, 4, 1, 0, 1, 4, 9])
from sklearn.svm import SVC
acc = []
for k in ("linear", "poly", "rbf"):
    m = SVC(kernel=k, degree=2, gamma=0.5, coef0=0, C=100).fit([[x] for x in XS], YS)
    acc.append(int((m.predict([[x] for x in XS]) == YS).sum()))
check("right out of 7: linear, poly, rbf", acc,[4, 7, 7])
m = SVC(kernel="rbf", gamma=0.5, C=100).fit([[x] for x in XS], YS)
check("rbf support vectors", sorted(int(XS[i]) for i in m.support_),[-2, -1, 1, 2])
q = 0.5
by_hand = sum(a * rbf((XS[i],), (q,), 0.5) for a, i in zip(m.dual_coef_[0], m.support_)) + m.intercept_[0]
check("decision at 0.5, by hand and by scikit-learn", [r(by_hand), r(m.decision_function([[q]])[0])],[1.713, 1.713])
check("rbf rule at -1.5, 1.5, 2.5", [r(v) for v in m.decision_function([[-1.5], [1.5], [2.5]])],[-0.057, -0.057, -1.384])
check("check yourself", [dot((1, 1), (2, 3)) ** 2, r(math.exp(-1 * 2))],[25, 0.135])

finish()
