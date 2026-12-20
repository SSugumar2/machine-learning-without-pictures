# Checks every number in 17-recurrent-networks-and-sequences/07-attention-on-rnns.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
H = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])   # encoder states for 3 input words
s = np.array([0.8, 0.2])                              # decoder state


def softmax(v):
    e = np.exp(v - v.max())
    return e / e.sum()


dot = H @ s
check("dot scores (Luong)", [r(v, 3) for v in dot],[0.8, 0.5, 0.2])
w_dot = softmax(dot)
check("attention weights", [r(v, 4) for v in w_dot],[0.4368, 0.3236, 0.2397])
check("context vector", [r(v, 4) for v in w_dot @ H],[0.5985, 0.4015])
Wg = np.array([[1.0, 0.5], [0.0, 2.0]])
gen = H @ (Wg @ s)
check("general scores (Luong): h . W s", [r(v, 3) for v in gen],[0.9, 0.65, 0.4])
W1 = np.array([[0.5, 0.0], [0.0, 0.5]])
W2 = np.array([[1.0, 0.0], [0.0, 1.0]])
v = np.array([1.0, -1.0])
add = np.array([v @ np.tanh(W1 @ h + W2 @ s) for h in H])
check("additive scores (Bahdanau): v . tanh(W1 h + W2 s)", [r(x, 4) for x in add],[0.6643, 0.3599, 0.0597])
w_add = softmax(add)
check("additive weights", [r(x, 4) for x in w_add],[0.4379, 0.3229, 0.2392])
check("context vector from additive weights", [r(x, 4) for x in w_add @ H],[0.5993, 0.4007])
check("weights add to 1", r(float(w_dot.sum()), 6),1)
check("check yourself", [r(float(softmax(np.array([0.0, 0.0]))[0]), 2), r(0.5 * 2 + 0.5 * 4, 1)],[0.5, 3])

finish()
