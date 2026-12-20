# Checks every number in 15-training-deep-networks-well/06-skip-connections.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
from tinynet import accuracy, forward, init, make_data, train
TRAIN = make_data(60, 0, flip=0.15)
VALID = make_data(1000, 1)
SIZES = [2, 64, 64, 1]

from tinynet import grads
DEEP = [2] + [16] * 20 + [1]
p0 = init(DEEP, 3, scale=0.3)
acts, masks = forward(p0, TRAIN[0])
g_plain = grads(p0, acts, masks, TRAIN[1])
acts_s, masks_s = forward(p0, TRAIN[0], skip=True)
g_skip = grads(p0, acts_s, masks_s, TRAIN[1], skip=True)
check("power of 10 of the first layer's gradient size at the start: plain, with skips", [r(math.log10(float(np.abs(g_plain[0][0]).mean())), 1), r(math.log10(float(np.abs(g_skip[0][0]).mean())), 1)], [-12.9, -1.5])
plain, lp = train(DEEP, (TRAIN, VALID), steps=3000, rate=0.05, seed=3, scale=0.3, every=1000)
skip, ls = train(DEEP, (TRAIN, VALID), steps=3000, rate=0.05, seed=3, scale=0.3, skip=True, every=1000)
check("20 hidden layers, plain: step, train loss, train acc, valid acc", [[s, r(a), r(c, 2), r(d, 3)] for s, a, b, c, d in lp],[0, 0.693, 0.58, 0.547, 1000, 0.688, 0.55, 0.529, 2000, 0.688, 0.55, 0.529, 3000, 0.688, 0.55, 0.529])
check("20 hidden layers, with skip connections", [[s, r(a), r(c, 2), r(d, 3)] for s, a, b, c, d in ls],[0, 0.676, 0.55, 0.529, 1000, 0.047, 0.98, 0.896, 2000, 0.037, 0.98, 0.885, 3000, 0.03, 0.98, 0.886])
check("check yourself", [1 + 0.0, 1 + 0.5],[1, 1.5])

finish()
