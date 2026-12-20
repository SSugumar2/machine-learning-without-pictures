# Checks every number in 09-clustering-reduction-and-patterns/10-ica-nmf-and-factor-analysis.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
t = np.arange(200)
s1 = np.sign(np.sin(t / 8))
s2 = (t % 25) / 12.5 - 1
S = np.column_stack([s1, s2])
A = np.array([[1, 0.5], [0.5, 1]])
Xm = S @ A.T
check("one moment: sources and mixes at t = 10", [r(s1[10]), r(s2[10]), r(Xm[10, 0]), r(Xm[10, 1])],[1, -0.2, 0.9, 0.3])


def excess_kurtosis(v):
    v = v - v.mean()
    return (v ** 4).mean() / (v ** 2).mean() ** 2 - 3


check("excess kurtosis: source 1, source 2, mix 1", [r(excess_kurtosis(s1), 2), r(excess_kurtosis(s2), 2), r(excess_kurtosis(Xm[:, 0]), 2)],[-1.99, -1.2, -1.71])
check("excess kurtosis of a normal sample is near 0", abs(excess_kurtosis(np.random.default_rng(0).normal(size=100000))) < 0.05,True)
from sklearn.decomposition import NMF, PCA, FactorAnalysis, FastICA
rec = FastICA(2, random_state=0, whiten="unit-variance").fit_transform(Xm)
corr = np.abs(np.corrcoef(np.column_stack([S, rec]).T)[:2, 2:])
check("best match of each source with a recovered signal (absolute correlation)", [r(corr[0].max()), r(corr[1].max())],[1, 1])
check("mixes match the sources less well", [r(abs(np.corrcoef(s1, Xm[:, 0])[0, 1])), r(abs(np.corrcoef(s2, Xm[:, 1])[0, 1]))],[0.96, 0.754])
# NMF: four shoppers, three items, built from two kinds of shopping
W = np.array([[2, 0], [1, 1], [0, 3], [1, 0]], float)
H = np.array([[1, 2, 0], [0, 1, 1]], float)
V = W @ H
check("the table", V.ravel().tolist(),[2, 4, 0, 1, 3, 1, 0, 3, 3, 1, 2, 0])
nmf = NMF(2, init="nndsvda", max_iter=20000, tol=1e-12, random_state=0)
Wf = nmf.fit_transform(V)
check("nmf rebuild error", r(nmf.reconstruction_err_, 3),0)
check("all parts are 0 or more", bool((Wf >= 0).all() and (nmf.components_ >= 0).all()),True)
# one multiplicative update of H from a start
W0 = np.array([[1, 1], [1, 1], [1, 2], [1, 0.5]])
H0 = np.ones((2, 3))
err0 = ((V - W0 @ H0) ** 2).sum()
H1 = H0 * (W0.T @ V) / (W0.T @ W0 @ H0)
err1 = ((V - W0 @ H1) ** 2).sum()
check("error before and after one update of H", [r(err0), r(err1)],[22.75, 9.069])
check("new H", [r(v) for v in H1.ravel()],[0.471, 1.412, 0.471, 0.326, 1.302, 0.651])
# factor analysis: three test scores driven by one ability
rng = np.random.default_rng(1)
f = rng.normal(size=5000)
load = np.array([0.9, 0.8, 0.5])
noise = np.array([0.3, 0.5, 0.8])
Xf = np.outer(f, load) + rng.normal(size=(5000, 3)) * noise
fa = FactorAnalysis(1, random_state=0).fit(Xf)
check("loadings found (size)", [r(abs(v), 2) for v in fa.components_[0]],[0.89, 0.8, 0.51])
check("noise variances found", [r(v, 2) for v in fa.noise_variance_],[0.1, 0.25, 0.63])
check("true noise variances", [r(v * v, 2) for v in noise],[0.09, 0.25, 0.64])
check("check yourself", [1 * 2 + 0.5 * 4, 0.5 * 2 + 1 * 4],[4, 5])

finish()
