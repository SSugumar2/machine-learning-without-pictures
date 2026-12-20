# Checks every number in 08-trees-and-ensembles/07-adaboost.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


XS = list(range(1, 11))
YS = [1, 1, 1, -1, -1, -1, 1, 1, 1, -1]


def stumps():
    for cut in [x + 0.5 for x in range(0, 11)]:
        for sign in (1, -1):
            yield cut, sign


def h(stump, x):
    cut, sign = stump
    return sign if x <= cut else -sign


def best_stump(w):
    return min(stumps(), key=lambda s: sum(wi for wi, x, y in zip(w, XS, YS) if h(s, x) != y))


def boost(rounds):
    w = [1 / len(XS)] * len(XS)
    out = []
    for _ in range(rounds):
        s = best_stump(w)
        err = sum(wi for wi, x, y in zip(w, XS, YS) if h(s, x) != y)
        say = 0.5 * math.log((1 - err) / err)
        w = [wi * math.exp(-say * y * h(s, x)) for wi, x, y in zip(w, XS, YS)]
        z = sum(w)
        w = [wi / z for wi in w]
        out.append((s, err, say, w))
    return out


def final(model, x):
    return sum(say * h(s, x) for s, err, say, w in model)


m = boost(3)
check("round 1: stump, error, say", [m[0][0][0], m[0][0][1], r(m[0][1]), r(m[0][2])],[3.5, 1, 0.3, 0.424])
check("round 1: new weights", [r(v) for v in m[0][3]],[0.071, 0.071, 0.071, 0.071, 0.071, 0.071, 0.167, 0.167, 0.167, 0.071])
check("right and wrong weights each sum to half", [r(sum(v for v, x, y in zip(m[0][3], XS, YS) if h(m[0][0], x) == y)), r(sum(v for v, x, y in zip(m[0][3], XS, YS) if h(m[0][0], x) != y))],[0.5, 0.5])
check("round 2: stump, error, say", [m[1][0][0], m[1][0][1], r(m[1][1]), r(m[1][2])],[9.5, 1, 0.214, 0.65])
check("round 2: new weights", [r(v) for v in m[1][3]],[0.045, 0.045, 0.045, 0.167, 0.167, 0.167, 0.106, 0.106, 0.106, 0.045])
check("round 3: stump, error, say", [m[2][0][0], m[2][0][1], r(m[2][1]), r(m[2][2])],[6.5, -1, 0.182, 0.752])
check("final scores", [r(final(m, x)) for x in XS],[0.321, 0.321, 0.321, -0.526, -0.526, -0.526, 0.978, 0.978, 0.978, -0.321])
check("right out of 10 after 1, 2, 3 rounds", [sum((final(m[:k], x) > 0) == (y > 0) for x, y in zip(XS, YS)) for k in (1, 2, 3)],[7, 7, 10])
check("say for error 0.1, 0.3, 0.5, 0.7", [r(0.5 * math.log((1 - e) / e)) for e in (0.1, 0.3, 0.5, 0.7)],[1.099, 0.424, 0, -0.424])
check("factor for wrong and for right at error 0.3", [r(math.exp(0.5 * math.log(0.7 / 0.3))), r(math.exp(-0.5 * math.log(0.7 / 0.3)))],[1.528, 0.655])
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
a = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=3, random_state=0).fit([[x] for x in XS], YS)
check("scikit-learn says are twice ours", [r(v) for v in a.estimator_weights_],[0.847, 1.299, 1.504])
check("scikit-learn predictions agree", list(a.predict([[x] for x in XS])) == [1 if final(m, x) > 0 else -1 for x in XS],True)
check("check yourself", [r(0.5 * math.log(0.8 / 0.2))],0.693)

finish()
