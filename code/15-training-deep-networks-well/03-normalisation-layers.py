# Checks every number in 15-training-deep-networks-well/03-normalisation-layers.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
EPS = 1e-5
# 2 examples, 2 channels, 3 positions each: shape (example, channel, position)
X = np.array([[[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]],
              [[4.0, 5.0, 6.0], [40.0, 50.0, 60.0]]])


def norm(x, axes):
    m = x.mean(axis=axes, keepdims=True)
    v = x.var(axis=axes, keepdims=True)
    return (x - m) / np.sqrt(v + EPS), m, v


bn, m, v = norm(X, (0, 2))
check("batch norm: mean and variance per channel", [r(float(t), 3) for t in m.ravel()] + [r(float(t), 3) for t in v.ravel()],[3.5, 35, 2.917, 291.667])
check("batch norm output, example 1, channel 1", [r(t, 3) for t in bn[0, 0]],[-1.464, -0.878, -0.293])
ln, m, v = norm(X, (1, 2))
check("layer norm: mean and variance per example", [r(float(t), 3) for t in m.ravel()] + [r(float(t), 3) for t in v.ravel()],[11, 27.5, 114.667, 539.917])
check("layer norm output, example 1, both channels", [r(t, 3) for t in ln[0].ravel()],[-0.934, -0.84, -0.747, -0.093, 0.84, 1.774])
inn, m, v = norm(X, (2,))
check("instance norm: means per example and channel", [r(float(t), 3) for t in m.ravel()],[2, 20, 5, 50])
check("instance norm output, example 1, channel 2", [r(t, 3) for t in inn[0, 1]],[-1.225, 0, 1.225])
# group norm with 1 group of 2 channels equals layer norm; with 2 groups of 1 equals instance norm
G = X.reshape(2, 1, 2, 3)
gn1 = ((G - G.mean(axis=(2, 3), keepdims=True)) / np.sqrt(G.var(axis=(2, 3), keepdims=True) + EPS)).reshape(X.shape)
check("group norm with one group equals layer norm", bool(np.allclose(gn1, ln)),True)
row = np.array([3.0, 4.0])
check("rms norm of (3, 4): rms, output", [r(math.sqrt((9 + 16) / 2), 4)] + [r(t / math.sqrt((9 + 16) / 2), 4) for t in row],[3.5355, 0.8485, 1.1314])
check("layer norm of (3, 4) for comparison", [r(t, 4) for t in (row - row.mean()) / np.sqrt(row.var() + EPS)],[-1, 1])
# twelve layers with weights that are too small: the spread fades without normalisation
rng = np.random.default_rng(0)
a = rng.normal(size=(500, 64))
b = a.copy()
spread_plain, spread_ln = [], []
for _ in range(12):
    W = rng.normal(0, 0.5 * math.sqrt(2 / 64), size=(64, 64))
    a = np.maximum(a @ W, 0)
    z = b @ W
    z = (z - z.mean(1, keepdims=True)) / np.sqrt(z.var(1, keepdims=True) + EPS)
    b = np.maximum(z, 0)
    spread_plain.append(float(a.std()))
    spread_ln.append(float(b.std()))
check("spread after layers 1, 6, 12: plain", [r(spread_plain[i], 5) for i in (0, 5, 11)],[0.42209, 0.01379, 0.00018])
check("spread after layers 1, 6, 12: with layer norm", [r(spread_ln[i], 3) for i in (0, 5, 11)],[0.581, 0.586, 0.633])
check("check yourself", [r((2 - 2) / 1, 1), r(math.sqrt((1 + 1) / 2), 1)],[0, 1])

finish()
