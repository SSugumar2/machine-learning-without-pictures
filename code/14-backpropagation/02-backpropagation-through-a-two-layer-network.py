# Checks every number in 14-backpropagation/02-backpropagation-through-a-two-layer-network.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


W0 = {"x1-h1": 0.15, "x2-h1": 0.2, "x1-h2": 0.25, "x2-h2": 0.3, "h1-o1": 0.4, "h2-o1": 0.45, "h1-o2": 0.5, "h2-o2": 0.55}
BH, BO = 0.35, 0.6
X1, X2 = 0.05, 0.1
T1, T2 = 0.01, 0.99


def forward(w):
    h1 = sigmoid(w["x1-h1"] * X1 + w["x2-h1"] * X2 + BH)
    h2 = sigmoid(w["x1-h2"] * X1 + w["x2-h2"] * X2 + BH)
    o1 = sigmoid(w["h1-o1"] * h1 + w["h2-o1"] * h2 + BO)
    o2 = sigmoid(w["h1-o2"] * h1 + w["h2-o2"] * h2 + BO)
    loss = 0.5 * (o1 - T1) ** 2 + 0.5 * (o2 - T2) ** 2
    return h1, h2, o1, o2, loss


h1, h2, o1, o2, L = forward(W0)
check("forward: h1, h2, o1, o2, loss", [r(v, 6) for v in (h1, h2, o1, o2, L)],[0.59327, 0.596884, 0.751365, 0.772928, 0.298371])
d_o1 = (o1 - T1) * o1 * (1 - o1)
d_o2 = (o2 - T2) * o2 * (1 - o2)
check("signal at o1 and o2 (dL/dz)", [r(d_o1, 6), r(d_o2, 6)],[0.138499, -0.038098])
g = {"h1-o1": d_o1 * h1, "h2-o1": d_o1 * h2, "h1-o2": d_o2 * h1, "h2-o2": d_o2 * h2}
d_h1 = (d_o1 * W0["h1-o1"] + d_o2 * W0["h1-o2"]) * h1 * (1 - h1)
d_h2 = (d_o1 * W0["h2-o1"] + d_o2 * W0["h2-o2"]) * h2 * (1 - h2)
check("signal at h1 and h2", [r(d_h1, 6), r(d_h2, 6)],[0.008771, 0.009954])
g.update({"x1-h1": d_h1 * X1, "x2-h1": d_h1 * X2, "x1-h2": d_h2 * X1, "x2-h2": d_h2 * X2})
NAMES = list(W0)
check("gradient of every wire, in the order x1-h1, x2-h1, x1-h2, x2-h2, h1-o1, h2-o1, h1-o2, h2-o2", [r(g[k], 6) for k in NAMES],[0.000439, 0.000877, 0.000498, 0.000995, 0.082167, 0.082668, -0.022603, -0.02274])


def loss_with(name, v):
    w = dict(W0)
    w[name] = v
    return forward(w)[4]


check("nudge test for every wire", [r(nudge(lambda v, k=k: loss_with(k, v), W0[k]), 6) for k in NAMES],[0.000439, 0.000877, 0.000498, 0.000995, 0.082167, 0.082668, -0.022603, -0.02274])
RATE = 0.5
W1 = {k: W0[k] - RATE * g[k] for k in NAMES}
check("new weights after one step of 0.5", [r(W1[k], 6) for k in NAMES],[0.149781, 0.199561, 0.249751, 0.299502, 0.358916, 0.408666, 0.511301, 0.56137])
check("loss before and after", [r(L, 6), r(forward(W1)[4], 6)],[0.298371, 0.291028])
LS = [L]
w = dict(W0)
for _ in range(10000):
    a1, a2, b1, b2, _l = forward(w)
    s1, s2 = (b1 - T1) * b1 * (1 - b1), (b2 - T2) * b2 * (1 - b2)
    t1 = (s1 * w["h1-o1"] + s2 * w["h1-o2"]) * a1 * (1 - a1)
    t2 = (s1 * w["h2-o1"] + s2 * w["h2-o2"]) * a2 * (1 - a2)
    gg = {"h1-o1": s1 * a1, "h2-o1": s1 * a2, "h1-o2": s2 * a1, "h2-o2": s2 * a2,
          "x1-h1": t1 * X1, "x2-h1": t1 * X2, "x1-h2": t2 * X1, "x2-h2": t2 * X2}
    w = {k: w[k] - RATE * gg[k] for k in NAMES}
check("after 10000 steps: loss, o1, o2", [r(forward(w)[4], 6), r(forward(w)[2], 4), r(forward(w)[3], 4)],[3.5e-05, 0.0159, 0.9841])
check("check yourself", [r(0.2 * 0.5 + 0.1 * 0.3, 3)],0.13)

finish()
