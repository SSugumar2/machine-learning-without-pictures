# Checks every number in 07-neighbours-probability-and-margins/05-support-vector-machine-the-widest-street.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


MINUS = {"Asha": (1, 1), "Ben": (0, 1), "Chitra": (1, 0), "Dev": (0, 0)}
PLUS = {"Esha": (3, 3), "Farid": (4, 3), "Gopal": (3, 4), "Hari": (4, 4)}
W, B = (0.5, 0.5), -2


def f(p, w=W, b=B):
    return w[0] * p[0] + w[1] * p[1] + b


check("rule values, minus side", [f(p) for p in MINUS.values()],[-1, -1.5, -1.5, -2])
check("rule values, plus side", [f(p) for p in PLUS.values()],[1, 1.5, 1.5, 2])
norm = math.hypot(*W)
check("length of w and street width", [r(norm), r(2 / norm)],[0.707, 2.828])
check("distance asha to esha", r(math.dist((1, 1), (3, 3))),2.828)
check("distance of each person from the middle line", [r(abs(f(p)) / norm) for p in list(MINUS.values()) + list(PLUS.values())],[1.414, 2.121, 2.121, 2.828, 1.414, 2.121, 2.121, 2.828])
# with two support vectors: w = alpha * (esha - asha) = alpha * (2, 2), and w must be (0.5, 0.5)
alpha = 0.5 / (3 - 1)
check("alpha", alpha,0.25)
check("w from alpha", [alpha * 2, alpha * 2],[0.5, 0.5])
check("b from esha", 1 - (0.5 * 3 + 0.5 * 3),-2)
check("new people: neha (2, 3), omar (2, 2), priya (5, 1)", [f((2, 3)), f((2, 2)), f((5, 1))],[0.5, 0, 1])
# a worse line that also separates: x + y = 4 shifted, w = (1, 0), b = -2
check("narrower street with w (1, 0), b -2", [[1 * p[0] - 2 for p in MINUS.values()], [1 * p[0] - 2 for p in PLUS.values()], r(2 / 1)],[-1, -2, -1, -2, 1, 2, 1, 2, 2])
from sklearn.svm import SVC
X = list(MINUS.values()) + list(PLUS.values())
y = [-1] * 4 + [1] * 4
m = SVC(kernel="linear", C=1e6).fit(X, y)
check("same as scikit-learn", [r(m.coef_[0][0]), r(m.coef_[0][1]), r(m.intercept_[0])],[0.5, 0.5, -2])
check("support vectors and their alphas", [m.support_vectors_.tolist(), [r(a) for a in m.dual_coef_[0]]],[1, 1, 3, 3, -0.25, 0.25])
check("check yourself", [r(2 / math.hypot(3, 4)), 0.5 * 2 + 0.5 * 1 - 2],[0.4, -0.5])

finish()
