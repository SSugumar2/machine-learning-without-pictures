# Checks every number in 14-backpropagation/06-through-convolution-and-pooling.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


X = [1.0, 2.0, -1.0, 3.0, 0.5]
K = [0.5, -1.0]


def conv(x, k):
    return [sum(k[j] * x[i + j] for j in range(len(k))) for i in range(len(x) - len(k) + 1)]


Yc = conv(X, K)
check("convolution outputs", Yc,[-1.5, 2, -3.5, 1])
G = [1.0, 0.5, -1.0, 2.0]   # gradient arriving at each output
gk = [sum(G[i] * X[i + j] for i in range(len(G))) for j in range(len(K))]
gx = [sum(G[i] * K[p - i] for i in range(len(G)) if 0 <= p - i < len(K)) for p in range(len(X))]
check("gradient for the two kernel weights (added over positions)", gk,[9, -0.5])
check("gradient for each input", gx,[0.5, -0.75, -1, 2, -2])


def L(k):
    return sum(g * y for g, y in zip(G, conv(X, k)))


check("nudge test for the kernel", [r(nudge(lambda v: L([v, K[1]]), K[0]), 6), r(nudge(lambda v: L([K[0], v]), K[1]), 6)],[9, -0.5])
check("each kernel weight is used at how many positions", len(Yc),4)
P = [1.0, 5.0, 3.0, 2.0]
mp = [max(P[0:2]), max(P[2:4])]
check("max pooling of pairs", mp,[5, 3])
up = [0.7, -0.4]
gp = [0.0] * 4
for k, g in enumerate(up):
    pair = [2 * k, 2 * k + 1]
    win = max(pair, key=lambda i: P[i])
    gp[win] += g
check("max pooling: gradients 0.7 and -0.4 arrive; where they go", gp,[0, 0.7, -0.4, 0])
check("average pooling of pairs and its gradient (half to each)", [[(P[0] + P[1]) / 2, (P[2] + P[3]) / 2], [up[i // 2] / 2 for i in range(4)]],[3, 2.5, 0.35, 0.35, -0.2, -0.2])
check("check yourself", [1 * 2 + 1 * 3 + 1 * 4],9)

finish()
