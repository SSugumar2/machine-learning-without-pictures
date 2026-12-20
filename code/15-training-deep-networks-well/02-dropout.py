# Checks every number in 15-training-deep-networks-well/02-dropout.md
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

a = np.array([0.4, 1.0, 0.0, 2.0])
mask = np.array([1, 0, 1, 1])
check("inverted dropout, keep 0.5: kept values doubled", (a * mask / 0.5).tolist(),[0.8, 0, 0, 4])
rng = np.random.default_rng(0)
many = np.array([(a * (rng.random(4) < 0.5) / 0.5) for _ in range(100000)]).mean(0)
check("average over 100000 random masks equals the input", [r(v, 2) for v in many],[0.4, 1, 0, 2])
check("old-style dropout: train without scaling, then multiply by 0.5 at prediction", (a * 0.5).tolist(),[0.2, 0.5, 0, 1])
base, lb = train(SIZES, (TRAIN, VALID), every=2000)
pdrop, ldrop = train(SIZES, (TRAIN, VALID), keep=0.5, every=2000)
check("no dropout: step, train loss, valid loss, valid acc", [[s, r(a_), r(b), r(d, 3)] for s, a_, b, c, d in lb],[0, 0.779, 0.803, 0.302, 2000, 0.058, 0.501, 0.869, 4000, 0.017, 0.689, 0.86, 6000, 0.005, 0.827, 0.856])
check("dropout keep 0.5", [[s, r(a_), r(b), r(d, 3)] for s, a_, b, c, d in ldrop],[0, 0.779, 0.803, 0.302, 2000, 0.142, 0.338, 0.888, 4000, 0.081, 0.555, 0.887, 6000, 0.066, 0.693, 0.875])
check("neurons switched off per step on average, of 128", 128 * 0.5,64)
check("check yourself", [r(3.0 / 0.8, 3), 0.0],[3.75, 0])

finish()
