# Checks every number in 15-training-deep-networks-well/07-transfer-learning-and-fine-tuning.md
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

BIG_A = make_data(2000, 10)
SMALL_B = make_data(6, 11, shift=0.2)
VALID_B = make_data(1000, 12, shift=0.2)
pa, la = train(SIZES, (BIG_A, VALID), steps=3000, every=3000)
check("task A: valid accuracy after training on 2000 points", r(la[-1][4], 3),0.994)
scratch, ls = train(SIZES, (SMALL_B, VALID_B), steps=1000, every=1000)
tuned, lt = train(SIZES, (SMALL_B, VALID_B), steps=1000, rate=0.02, start=pa, every=1000)
frozen, lf = train(SIZES, (SMALL_B, VALID_B), steps=1000, rate=0.2, start=pa, freeze=2, every=1000)
check("task B, 6 points: from scratch, valid acc", r(ls[-1][4], 3),0.879)
check("task B: task A's network with no training", r(lt[0][4], 3),0.907)
check("task B: fine-tuned, all layers, small rate", r(lt[-1][4], 3),0.93)
check("task B: first two layers frozen, last layer trained", r(lf[-1][4], 3),0.935)
check("parameters trained when two layers are frozen, of all", [65, sum(W.size + b.size for W, b in pa)],[65, 4417])


def softmax(z, t=1.0):
    e = [math.exp(v / t) for v in z]
    return [v / sum(e) for v in e]


T = [3.0, 1.0, 0.2]
check("teacher's chances at temperature 1 and 2", [[r(v, 3) for v in softmax(T)], [r(v, 3) for v in softmax(T, 2)]],[0.836, 0.113, 0.051, 0.619, 0.228, 0.153])
S = [2.0, 1.5, 0.1]
soft_t, soft_s = softmax(T, 2), softmax(S, 2)
kl = sum(p * math.log(p / q) for p, q in zip(soft_t, soft_s))
ce = -math.log(softmax(S)[0])
check("student: distillation part (KL at temperature 2, times 4) and true-label part", [r(4 * kl, 4), r(ce, 4)],[0.2161, 0.5631])
check("mixed loss with weight 0.5", r(0.5 * 4 * kl + 0.5 * ce, 4),0.3896)
check("check yourself", [r(math.exp(2 / 2) / (math.exp(2 / 2) + math.exp(0)), 3)],0.731)

finish()
