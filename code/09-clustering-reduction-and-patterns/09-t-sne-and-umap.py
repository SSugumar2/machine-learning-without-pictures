# Checks every number in 09-clustering-reduction-and-patterns/09-t-sne-and-umap.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
# four people on a line, as seen from Asha at 0
DIST = [1, 2, 10]


def p_given(dists, sigma):
    w = [math.exp(-d * d / (2 * sigma * sigma)) for d in dists]
    return [v / sum(w) for v in w]


def perplexity(p):
    h = -sum(v * math.log2(v) for v in p if v > 0)
    return 2 ** h


check("asha's neighbour chances, sigma 1", [r(v) for v in p_given(DIST, 1)],[0.818, 0.182, 0])
check("perplexity with sigma 1", r(perplexity(p_given(DIST, 1))),1.608)
check("sigma 2: chances and perplexity", [r(v) for v in p_given(DIST, 2)] + [r(perplexity(p_given(DIST, 2)))],[0.593, 0.407, 0, 1.966])
check("perplexity of 2 and 4 equal neighbours", [perplexity([0.5, 0.5]), perplexity([0.25] * 4)],[2, 4])
check("gaussian and student t weight at distances 1, 3, 10", [[r(math.exp(-d * d / 2), 4), r(1 / (1 + d * d), 4)] for d in (1, 3, 10)],[0.6065, 0.5, 0.0111, 0.1, 0, 0.0099])
P = [0.6, 0.3, 0.1]


def kl(p, q):
    return sum(a * math.log(a / b) for a, b in zip(p, q))


check("KL of P from Q1 = (0.5, 0.4, 0.1) and Q2 = (0.1, 0.3, 0.6)", [r(kl(P, [0.5, 0.4, 0.1])), r(kl(P, [0.1, 0.3, 0.6]))],[0.023, 0.896])
check("near pair shown far costs more than far pair shown near", [r(0.6 * math.log(0.6 / 0.1)), r(0.1 * math.log(0.1 / 0.6))],[1.075, -0.179])
check("umap memberships: distances 1, 1.5, 3, rho 1, sigma 1", [r(math.exp(-(d - 1) / 1)) for d in (1, 1.5, 3)],[1, 0.607, 0.135])
# three groups in 10 columns: A and B are 10 apart, C is 100 away
rng = np.random.default_rng(0)
centres = np.zeros((3, 10))
centres[1, 0] = 10
centres[2, 0] = 100
X = np.vstack([c + rng.normal(0, 1, (20, 10)) for c in centres])
labels = np.repeat([0, 1, 2], 20)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
import umap
emb = {"pca": PCA(2).fit_transform(X),
       "tsne": TSNE(2, perplexity=10, random_state=0).fit_transform(X),
       "umap": umap.UMAP(n_neighbors=10, random_state=0, n_jobs=1).fit_transform(X)}


def gap(e, a, b):
    return np.linalg.norm(e[labels == a].mean(0) - e[labels == b].mean(0))


check("distance between group centres in the data: A-B, A-C", [r(gap(X, 0, 1), 0), r(gap(X, 0, 2), 0)],[10, 100])
check("ratio A-C over A-B: data, pca", [r(gap(X, 0, 2) / gap(X, 0, 1), 1), r(gap(emb["pca"], 0, 2) / gap(emb["pca"], 0, 1), 1)],[9.8, 9.9])
check("same ratio in t-SNE and UMAP", [r(gap(emb["tsne"], 0, 2) / gap(emb["tsne"], 0, 1), 1), r(gap(emb["umap"], 0, 2) / gap(emb["umap"], 0, 1), 1)],[1, 1.9])
check("trustworthiness of 5 nearest neighbours: pca, tsne, umap", [r(trustworthiness(X, emb[k], n_neighbors=5), 2) for k in ("pca", "tsne", "umap")],[0.94, 0.97, 0.96])
check("check yourself", [perplexity([1 / 8] * 8), r(1 / (1 + 2 * 2), 1)],[8, 0.2])

finish()
