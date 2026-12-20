# Checks every number in 09-clustering-reduction-and-patterns/07-principal-component-analysis.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


XS = [1, 2, 3, 4, 5]
YS = [2, 3, 5, 4, 6]
n = 5
mx, my = sum(XS) / n, sum(YS) / n
cx = [x - mx for x in XS]
cy = [y - my for y in YS]
sxx = sum(a * a for a in cx) / (n - 1)
syy = sum(b * b for b in cy) / (n - 1)
sxy = sum(a * b for a, b in zip(cx, cy)) / (n - 1)
check("means", [mx, my],[3, 4])
check("covariance matrix", [sxx, r(sxy), r(syy)],[2.5, 2.25, 2.5])
tr, det = sxx + syy, sxx * syy - sxy ** 2
l1 = tr / 2 + math.sqrt(tr * tr / 4 - det)
l2 = tr / 2 - math.sqrt(tr * tr / 4 - det)
check("eigenvalues", [r(l1), r(l2)],[4.75, 0.25])
v = (sxy, l1 - sxx)
norm = math.hypot(*v)
w = (v[0] / norm, v[1] / norm)
check("first direction", [r(w[0]), r(w[1])],[0.707, 0.707])
check("second direction, at right angles", [r(-w[1]), r(w[0])],[-0.707, 0.707])
check("explained share", [r(l1 / tr), r(l2 / tr)],[0.95, 0.05])
z = [a * w[0] + b * w[1] for a, b in zip(cx, cy)]
check("scores on the first direction", [r(t) for t in z],[-2.828, -1.414, 0.707, 0.707, 2.828])
check("variance of the scores equals the first eigenvalue", r(sum(t * t for t in z) / (n - 1)),4.75)
back = [(mx + t * w[0], my + t * w[1]) for t in z]
check("rebuilt points from one direction", [[r(p, 2), r(q, 2)] for p, q in back],[1, 2, 2, 3, 3.5, 4.5, 3.5, 4.5, 5, 6])
check("squared rebuild error per point, total over n - 1", r(sum((x - p) ** 2 + (y - q) ** 2 for (p, q), x, y in zip(back, XS, YS)) / (n - 1)),0.25)
check("angle of the first direction in degrees", r(math.degrees(math.atan2(w[1], w[0])), 1),45)
check("variance along the x axis and along the first direction", [sxx, r(l1)],[2.5, 4.75])
from sklearn.decomposition import PCA
import numpy as np
p = PCA().fit(np.column_stack([XS, YS]))
check("same as scikit-learn", [r(v) for v in p.explained_variance_] + [r(v) for v in p.explained_variance_ratio_],[4.75, 0.25, 0.95, 0.05])
check("scree: shares for eigenvalues 5, 3, 1, 0.5, 0.5", [v / 10 for v in (5, 3, 1, 0.5, 0.5)],[0.5, 0.3, 0.1, 0.05, 0.05])
check("check yourself", [r(8 / 10), r((8 + 1.5) / 10, 2)],[0.8, 0.95])

finish()
