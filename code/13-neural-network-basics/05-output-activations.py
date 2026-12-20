# Checks every number in 13-neural-network-basics/05-output-activations.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
Z = [2.0, 1.0, 0.1]


def softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    return [v / sum(e) for v in e]


def log_softmax(z):
    m = max(z)
    lse = m + math.log(sum(math.exp(v - m) for v in z))
    return [v - lse for v in z]


check("exponentials", [r(math.exp(v), 3) for v in Z],[7.389, 2.718, 1.105])
check("softmax", [r(v, 3) for v in softmax(Z)],[0.659, 0.242, 0.099])
check("softmax adds to 1", r(sum(softmax(Z)), 6),1)
check("adding 100 to every score changes nothing", [r(v, 3) for v in softmax([v + 100 for v in Z])],[0.659, 0.242, 0.099])
check("log-softmax", [r(v, 3) for v in log_softmax(Z)],[-0.417, -1.417, -2.317])
check("cross-entropy if class 1 is right: from softmax, from log-softmax", [r(-math.log(softmax(Z)[0]), 4), r(-log_softmax(Z)[0], 4)],[0.417, 0.417])
big = [1000.0, 999.0]
with np.errstate(over="ignore", invalid="ignore"):
    naive = np.exp(np.array(big)) / np.exp(np.array(big)).sum()
check("naive softmax of 1000 and 999 fails", bool(np.isnan(naive).any()),True)
check("stable softmax of 1000 and 999", [r(v, 4) for v in softmax(big)],[0.7311, 0.2689])
check("sigmoid of 2 equals softmax of (2, 0)", [r(1 / (1 + math.exp(-2)), 4), r(softmax([2, 0])[0], 4)],[0.8808, 0.8808])
check("temperature 0.5 and 2 on the scores", [[r(v, 3) for v in softmax([v / 0.5 for v in Z])], [r(v, 3) for v in softmax([v / 2 for v in Z])]],[0.864, 0.117, 0.019, 0.502, 0.304, 0.194])
check("check yourself", [r(softmax([0, 0, 0])[0], 3), r(softmax([math.log(3), 0])[0], 2)],[0.333, 0.75])

finish()
