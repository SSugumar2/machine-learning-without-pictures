# Checks every number in 17-recurrent-networks-and-sequences/04-gru.md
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


P = {"z": (0.5, 0.4, 0.0), "r": (0.6, 0.3, 0.0), "n": (0.9, 0.5, 0.0)}
XS = [1.0, -0.5]


def gru_step(x, h):
    z = sigmoid(P["z"][0] * x + P["z"][1] * h + P["z"][2])
    rr = sigmoid(P["r"][0] * x + P["r"][1] * h + P["r"][2])
    n = math.tanh(P["n"][0] * x + P["n"][1] * (rr * h) + P["n"][2])
    return z, rr, n, (1 - z) * n + z * h


h = 0.0
trace = []
for x in XS:
    z, rr, n, h = gru_step(x, h)
    trace.append([r(v, 4) for v in (z, rr, n, h)])
check("step 1: update, reset, candidate, hidden", trace[0],[0.6225, 0.6457, 0.7163, 0.2704])
check("step 2", trace[1],[0.4646, 0.4455, -0.3712, -0.0731])
check("update gate 1 keeps the old hidden value 0.7", (1 - 1) * 0.3 + 1 * 0.7,0.7)
check("parameters for 10 inputs, 32 units: GRU (classic), GRU (Keras reset_after), LSTM",
      [3 * (10 * 32 + 32 * 32 + 32), 3 * (10 * 32 + 32 * 32 + 2 * 32), 4 * (10 * 32 + 32 * 32 + 32)], [4128, 4224, 5504])
check("check yourself", [r(0.5 * 0.2 + 0.5 * 0.8, 2), 3 * (1 * 1 + 1 * 1 + 1)],[0.5, 9])

finish()
