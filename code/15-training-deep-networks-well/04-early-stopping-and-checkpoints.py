# Checks every number in 15-training-deep-networks-well/04-early-stopping-and-checkpoints.md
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

TEST = make_data(1000, 2)
params, log = train(SIZES, (TRAIN, VALID), steps=6000, every=250)
check("valid loss every 1000 steps", [r(b, 3) for s, a, b, c, d in log if s % 1000 == 0],[0.803, 0.355, 0.501, 0.602, 0.689, 0.773, 0.827])
check("train loss every 1000 steps", [r(a, 3) for s, a, b, c, d in log if s % 1000 == 0],[0.779, 0.09, 0.058, 0.034, 0.017, 0.008, 0.005])
best = min(log, key=lambda t: t[2])
check("best step and its valid loss", [best[0], r(best[2], 3)],[500, 0.253])


def stop_at(log, patience):
    best_loss, best_step, waited = float("inf"), 0, 0
    for s, a, b, c, d in log:
        if b < best_loss:
            best_loss, best_step, waited = b, s, 0
        else:
            waited += 1
            if waited >= patience:
                return s, best_step
    return log[-1][0], best_step


check("patience 4 checks: stops at, goes back to", list(stop_at(log, 4)),[1500, 500])
ckpt, _ = train(SIZES, (TRAIN, VALID), steps=best[0], every=10 ** 9)
check("test accuracy: final weights, checkpoint at best step", [r(accuracy(params, TEST), 3), r(accuracy(ckpt, TEST), 3)],[0.838, 0.876])
check("test loss: final, checkpoint", [r(log[-1][2], 3), r(best[2], 3)],[0.827, 0.253])
check("check yourself", list(stop_at([(0, 0, 1.0, 0, 0), (1, 0, 0.8, 0, 0), (2, 0, 0.9, 0, 0), (3, 0, 0.85, 0, 0), (4, 0, 0.95, 0, 0)], 2)),[3, 1])

finish()
