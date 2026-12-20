# Checks every number in 17-recurrent-networks-and-sequences/05-bidirectional-and-stacked-rnns.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
XS = [1.0, 0.5, -1.0]


def rnn(xs, w, u):
    h, out = 0.0, []
    for x in xs:
        h = math.tanh(w * x + u * h)
        out.append(h)
    return out


fwd = rnn(XS, 0.8, 0.5)
bwd = rnn(XS[::-1], 0.6, 0.4)[::-1]
check("forward reading", [r(v, 4) for v in fwd],[0.664, 0.6243, -0.4525])
check("backward reading, put back in order", [r(v, 4) for v in bwd],[0.5608, 0.085, -0.537])
check("bidirectional output at step 2: forward and backward joined", [r(fwd[1], 4), r(bwd[1], 4)],[0.6243, 0.085])
layer2 = rnn(fwd, 1.0, 0.3)
check("stacked: second layer reads the first layer's outputs", [r(v, 4) for v in layer2],[0.581, 0.6633, -0.2482])
seq = np.array([1.0, 2.0, 0.0, -1.0, 3.0])
k = np.array([0.5, 1.0, -0.5])
check("1D convolution with kernel (0.5, 1, -0.5)", [float((seq[i:i + 3] * k).sum()) for i in range(3)],[2.5, 1.5, -2.5])
check("parameters: bidirectional LSTM, 10 inputs, 32 units each way", 2 * 4 * (10 * 32 + 32 * 32 + 32),11008)
check("Conv1D 10 channels in, 32 filters, kernel 3", (3 * 10 + 1) * 32,992)
check("check yourself", [2 * 16, (5 * 4 + 1) * 8],[32, 168])

finish()
