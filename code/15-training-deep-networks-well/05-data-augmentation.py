# Checks every number in 15-training-deep-networks-well/05-data-augmentation.md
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

IMG = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
check("flip left to right", IMG[:, ::-1].ravel().tolist(),[3, 2, 1, 6, 5, 4, 9, 8, 7])
check("rotate a quarter turn to the left", np.rot90(IMG).ravel().tolist(),[3, 6, 9, 2, 5, 8, 1, 4, 7])
shifted = np.zeros_like(IMG)
shifted[:, 1:] = IMG[:, :-1]
check("shift one to the right, filling with 0", shifted.ravel().tolist(),[0, 1, 2, 0, 4, 5, 0, 7, 8])
cut = IMG.copy()
cut[0:2, 0:2] = 0
check("cutout of the top-left 2 by 2", cut.ravel().tolist(),[0, 0, 3, 0, 0, 6, 7, 8, 9])
rng = np.random.default_rng(0)
noisy = IMG + rng.normal(0, 0.5, IMG.shape)
check("noise added, first row", [r(v, 2) for v in noisy[0]],[1.06, 1.93, 3.32])
xa, ya = np.array([1.0, 0.0]), np.array([1.0, 0.0])
xb, yb = np.array([0.0, 1.0]), np.array([0.0, 1.0])
lam = 0.7
check("mixup with lambda 0.7: input and label", (lam * xa + (1 - lam) * xb).tolist() + (lam * ya + (1 - lam) * yb).tolist(),[0.7, 0.3, 0.7, 0.3])
base, lb = train(SIZES, (TRAIN, VALID), every=2000)
j1, lj1 = train(SIZES, (TRAIN, VALID), jitter=0.05, every=2000)
j2, lj2 = train(SIZES, (TRAIN, VALID), jitter=0.15, every=2000)
check("no augmentation: step, train loss, valid loss, valid acc", [[s, r(a), r(b), r(d, 3)] for s, a, b, c, d in lb],[0, 0.779, 0.803, 0.302, 2000, 0.058, 0.501, 0.869, 4000, 0.017, 0.689, 0.86, 6000, 0.005, 0.827, 0.856])
check("noise 0.05 added to inputs each step", [[s, r(a), r(b), r(d, 3)] for s, a, b, c, d in lj1],[0, 0.779, 0.803, 0.302, 2000, 0.07, 0.382, 0.87, 4000, 0.041, 0.506, 0.863, 6000, 0.032, 0.499, 0.867])
check("noise 0.15", [[s, r(a), r(b), r(d, 3)] for s, a, b, c, d in lj2],[0, 0.779, 0.803, 0.302, 2000, 0.176, 0.196, 0.939, 4000, 0.15, 0.206, 0.931, 6000, 0.152, 0.218, 0.926])
check("check yourself", np.fliplr(np.array([[1, 2], [3, 4]])).ravel().tolist(),[2, 1, 4, 3])

finish()
