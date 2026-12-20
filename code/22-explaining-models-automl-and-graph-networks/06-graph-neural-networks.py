# Checks every number in 22-explaining-models-automl-and-graph-networks/06-graph-neural-networks.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
import networkx as nx
G = nx.Graph([(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)])
A = nx.to_numpy_array(G, nodelist=range(5))
H = np.array([[1.0], [2.0], [0.0], [3.0], [1.0]])
check("neighbours of each node", [sorted(G.neighbors(i)) for i in range(5)],[1, 2, 0, 2, 0, 1, 3, 2, 4, 3])
check("mean of neighbours' features (one message step)", [r(float(H[list(G.neighbors(i))].mean()), 3) for i in range(5)],[1, 0.5, 2, 0.5, 3])
At = A + np.eye(5)
d = At.sum(1)
check("degrees with self loops", d.tolist(),[3, 3, 4, 3, 2])
Ahat = np.diag(d ** -0.5) @ At @ np.diag(d ** -0.5)
check("node 2's row of the normalised table", [r(v, 4) for v in Ahat[2]],[0.2887, 0.2887, 0.25, 0.2887, 0])
check("without self loops, D^-1/2 A D^-1/2 equals I minus networkx's normalised Laplacian",
      bool(np.allclose(np.diag(A.sum(1) ** -0.5) @ A @ np.diag(A.sum(1) ** -0.5), np.eye(5) - nx.normalized_laplacian_matrix(G, nodelist=range(5)).toarray())), True)
W = np.array([[1.0, 0.5]])
out = np.maximum(0, Ahat @ H @ W)
check("GCN layer output, 2 features per node", [[r(v, 4) for v in row] for row in out],[1, 0.5, 1, 0.5, 1.7321, 0.866, 1.4082, 0.7041, 1.7247, 0.8624])
check("node 2 by hand: weighted sum of itself and neighbours", r(sum(H[j, 0] / math.sqrt(d[2] * d[j]) for j in (0, 1, 2, 3)), 4),1.7321)
Ws, Wn = 1.0, 0.5
sage = [Ws * H[i, 0] + Wn * float(H[list(G.neighbors(i))].mean()) for i in range(5)]
check("GraphSAGE mean: own times 1 plus neighbour mean times 0.5", [r(v, 3) for v in sage],[1.5, 2.25, 1, 3.25, 2.5])
a_self, a_nb = 0.2, 1.0
nb = [2, 0, 1, 3]                   # node 2 and its neighbours, itself included


def lrelu(z):
    return z if z > 0 else 0.2 * z


e = [lrelu(a_self * H[2, 0] + a_nb * H[j, 0]) for j in nb]
att = np.exp(e) / np.exp(e).sum()
check("GAT: scores for node 2 attending to 2, 0, 1, 3", [r(v, 3) for v in e],[0, 1, 2, 3])
check("attention shares", [r(v, 4) for v in att],[0.0321, 0.0871, 0.2369, 0.6439])
check("new feature of node 2", r(float(att @ H[nb, 0]), 4),2.4927)
check("nodes reached from node 0 after 1, 2, 3 layers", [len(nx.single_source_shortest_path_length(G, 0, cutoff=k)) for k in (1, 2, 3)],[3, 4, 5])
check("check yourself", [(2 + 4 + 6) / 3, r(4 / math.sqrt(2 * 2), 1)],[4, 2])

finish()
