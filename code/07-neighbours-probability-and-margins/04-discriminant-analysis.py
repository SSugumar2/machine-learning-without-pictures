# Checks every number in 07-neighbours-probability-and-margins/04-discriminant-analysis.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


A, B = [1, 2, 3], [5, 7, 9]


def mean(v):
    return sum(v) / len(v)


def squares(v):
    m = mean(v)
    return sum((x - m) ** 2 for x in v)


def normal(x, m, var):
    return math.exp(-(x - m) ** 2 / (2 * var)) / math.sqrt(2 * math.pi * var)


def lda_score(x, m, var):
    return x * m / var - m * m / (2 * var)


pooled = (squares(A) + squares(B)) / (len(A) + len(B))
check("means and pooled variance", [mean(A), mean(B), pooled],[2, 7, 1.6666666667])
check("lda scores at 4 for A and B", [r(lda_score(4, 2, pooled)), r(lda_score(4, 7, pooled))],[3.6, 2.1])
check("lda boundary", (2 + 7) / 2,4.5)
pa = normal(4, 2, pooled)
pb = normal(4, 7, pooled)
check("lda chance of A at 4", r(pa / (pa + pb)),0.818)
check("log ratio B over A at x = 4 and 4.5", [r(math.log(pb / pa)), r(math.log(normal(4.5, 7, pooled) / normal(4.5, 2, pooled)))],[-1.5, 0])
check("slope and start of the log ratio", [r((7 - 2) / pooled), r((49 - 4) / (2 * pooled))],[3, 13.5])
va, vb = squares(A) / 3, squares(B) / 3
check("qda variances", [va, vb],[0.6666666667, 2.6666666667])


def qda_log_ratio(x):
    return math.log(normal(x, 7, vb) / normal(x, 2, va))


# log ratio = 0 is a quadratic a x^2 + b x + c = 0
qa_ = 1 / (2 * va) - 1 / (2 * vb)
qb_ = 7 / vb - 2 / va
qc_ = 4 / (2 * va) - 49 / (2 * vb) - 0.5 * math.log(vb / va)
disc = math.sqrt(qb_ ** 2 - 4 * qa_ * qc_)
roots = sorted([(-qb_ - disc) / (2 * qa_), (-qb_ + disc) / (2 * qa_)])
check("quadratic parts", [r(qa_), r(qb_), r(qc_)],[0.562, -0.375, -6.881])
check("qda boundaries", [r(x, 2) for x in roots],[-3.18, 3.85])
check("qda log ratio is 0 there", [r(qda_log_ratio(x), 6) for x in roots],[0, 0])
qa, qb = normal(4, 2, va), normal(4, 7, vb)
check("qda chance of A at 4", r(qa / (qa + qb)),0.35)
check("qda at -5: which class", ["B" if qda_log_ratio(-5) > 0 else "A"],'B')
# Fisher direction in two columns
FA = [(1, 2), (2, 3), (3, 3)]
FB = [(5, 4), (6, 6), (7, 5)]


def scatter(points):
    mx, my = mean([p[0] for p in points]), mean([p[1] for p in points])
    s = [[0, 0], [0, 0]]
    for x, y in points:
        d = (x - mx, y - my)
        for i in range(2):
            for j in range(2):
                s[i][j] += d[i] * d[j]
    return s, (mx, my)


sa, ma = scatter(FA)
sb, mb = scatter(FB)
sw = [[sa[i][j] + sb[i][j] for j in range(2)] for i in range(2)]
w = solve(sw, [mb[0] - ma[0], mb[1] - ma[1]])
check("within scatter", sw,[4, 2, 2, 2.6666666667])
check("fisher direction, scaled so the first part is 1", [1, r(w[1] / w[0])],[1, 0.222])
check("projections of A then B", [r(x + w[1] / w[0] * y, 2) for x, y in FA + FB],[1.44, 2.67, 3.67, 5.89, 7.33, 8.11])
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
X = [[v] for v in A + B]
y = [0, 0, 0, 1, 1, 1]
check("same as scikit-learn at 4", [r(LinearDiscriminantAnalysis().fit(X, y).predict_proba([[4]])[0][0]),
      r(QuadraticDiscriminantAnalysis().fit(X, y).predict_proba([[4]])[0][0])], [0.818, 0.35])
lda2 = LinearDiscriminantAnalysis().fit(FA + FB, y)
check("scikit-learn direction", r(lda2.scalings_[1][0] / lda2.scalings_[0][0]),0.222)
check("check yourself", (10 + 20) / 2,15)

finish()
