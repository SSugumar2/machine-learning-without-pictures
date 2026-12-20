# Checks every number in 19-models-that-create-data/08-boltzmann-machines-and-normalizing-flows.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import itertools
import numpy as np
a = np.array([0.5, -0.5])     # visible biases
b = np.array([0.2])           # hidden bias
W = np.array([[1.0], [-1.0]])


def energy(v, h):
    v, h = np.array(v, float), np.array(h, float)
    return float(-(a @ v) - (b @ h) - v @ W @ h)


states = list(itertools.product([0, 1], [0, 1], [0, 1]))
E = [energy(s[:2], s[2:]) for s in states]
check("energy of each state (v1, v2, h)", [[*s, r(e, 2)] for s, e in zip(states, E)],[0, 0, 0, 0, 0, 0, 1, -0.2, 0, 1, 0, 0.5, 0, 1, 1, 1.3, 1, 0, 0, -0.5, 1, 0, 1, -1.7, 1, 1, 0, 0, 1, 1, 1, -0.2])
Z = sum(math.exp(-e) for e in E)
check("partition function Z", r(Z, 4),12.4445)
probs = [math.exp(-e) / Z for e in E]
check("chance of each state", [r(p_, 4) for p_ in probs],[0.0804, 0.0981, 0.0487, 0.0219, 0.1325, 0.4399, 0.0804, 0.0981])
best = states[int(np.argmax(probs))]
check("most likely state", list(best),[1, 0, 1])
check("chance hidden is 1 given v = (1, 0): sigmoid(b + v W)", r(1 / (1 + math.exp(-(0.2 + 1.0))), 4),0.7685)
pv = probs[states.index((1, 0, 1))] / (probs[states.index((1, 0, 0))] + probs[states.index((1, 0, 1))])
check("same from the table", r(pv, 4),0.7685)
check("states to add up for Z with 100 units", 2 ** 100 > 10 ** 30,True)
# a normalising flow in one dimension: x = 2 z + 1, z standard normal
A_, B_ = 2.0, 1.0


def pz(z):
    return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def px(x):
    return pz((x - B_) / A_) / abs(A_)


from scipy.integrate import quad
check("density of x at 1 and at 3", [r(px(1), 4), r(px(3), 4)],[0.1995, 0.121])
check("it still adds up to 1", r(quad(px, -30, 30)[0], 6),1)
check("log likelihood of x = 3", r(math.log(px(3)), 4),-2.1121)
check("two flow steps: total scale and log of it", [2.0 * 0.5 * 3.0, r(math.log(2.0) + math.log(0.5) + math.log(3.0), 4)],[3, 1.0986])
check("check yourself", [r(math.exp(-1) / (math.exp(-1) + math.exp(-2)), 3), r(pz(0) / 4, 4)],[0.731, 0.0997])

finish()
