# Checks every number in 17-recurrent-networks-and-sequences/02-simple-rnn.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
Wx = np.array([[0.5, -0.3]])            # 1 input to 2 hidden
Wh = np.array([[0.4, 0.1], [-0.2, 0.3]])
b = np.array([0.0, 0.1])
Wy = np.array([[1.0], [-1.0]])
XS = [1.0, 0.5, -1.0]


def step(x, h):
    return np.tanh(x * Wx[0] + h @ Wh + b)


h = np.zeros(2)
hs = []
for x in XS:
    h = step(x, h)
    hs.append(h)
check("h1", [r(v, 4) for v in hs[0]],[0.4621, -0.1974])
check("h2", [r(v, 4) for v in hs[1]],[0.4417, -0.0629])
check("h3", [r(v, 4) for v in hs[2]],[-0.3011, 0.4014])
check("many-to-one: output from h3", r(float(hs[2] @ Wy[:, 0]), 4),-0.7025)
check("many-to-many: an output at every step", [r(float(v @ Wy[:, 0]), 4) for v in hs],[0.6595, 0.5046, -0.7025])
# one-to-many: start from one input, then feed each output back as the next input
h, x, outs = np.zeros(2), 1.0, []
for _ in range(3):
    h = step(x, h)
    x = float(h @ Wy[:, 0])
    outs.append(r(x, 4))
check("one-to-many, feeding outputs back", outs,[0.6595, 0.614, 0.5526])
check("parameters: 1 input, 2 hidden (Wx, Wh, b)", Wx.size + Wh.size + b.size,8)
check("parameters of a SimpleRNN with 10 inputs and 32 units", 10 * 32 + 32 * 32 + 32,1376)
check("check yourself", [r(math.tanh(0.5 * 2 + 0.5 * 0), 3), 3 * 4 + 4 * 4 + 4],[0.762, 32])

finish()
