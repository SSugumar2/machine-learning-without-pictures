# Checks every number in 17-recurrent-networks-and-sequences/03-lstm.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


# one input, one hidden number; weights (input, hidden, bias) for each gate
P = {"f": (0.5, 0.4, 1.0), "i": (0.6, 0.3, 0.0), "o": (0.7, 0.2, 0.0), "g": (0.9, 0.5, 0.0)}
XS = [1.0, -0.5]


def lstm_step(x, h, c):
    s = {k: w * x + u * h + b for k, (w, u, b) in P.items()}
    f, i, o, g = sigmoid(s["f"]), sigmoid(s["i"]), sigmoid(s["o"]), math.tanh(s["g"])
    c_new = f * c + i * g
    h_new = o * math.tanh(c_new)
    return f, i, o, g, c_new, h_new


h, c = 0.0, 0.0
trace = []
for x in XS:
    f, i, o, g, c, h = lstm_step(x, h, c)
    trace.append([r(v, 4) for v in (f, i, o, g, c, h)])
check("step 1: forget, input, output, candidate, cell, hidden", trace[0],[0.8176, 0.6457, 0.6682, 0.7163, 0.4625, 0.2887])
check("step 2", trace[1],[0.7038, 0.4469, 0.4275, -0.2965, 0.193, 0.0815])
# keeping memory: forget 1 and input 0 leave the cell unchanged
check("cell with forget 1, input 0, old cell 0.8", 1 * 0.8 + 0 * 0.5,0.8)
check("cell after 50 steps with forget 0.99 and 0.5", [r(0.99 ** 50, 4), r(0.5 ** 50, 18)],[0.605, 0.0])
check("gradient from c(t) back to c(t - 1) is the forget gate: nudge test at step 2", [trace[1][0], r(nudge(lambda cc: lstm_step(XS[1], trace[0][5], cc)[4], trace[0][4]), 4)],[0.7038, 0.7038])
check("parameters: 10 inputs, 32 units", 4 * (10 * 32 + 32 * 32 + 32),5504)
check("check yourself", [r(0.5 * 2 + 1 * 0.3, 2), r(0.9 * 0, 1)],[1.3, 0])

finish()
