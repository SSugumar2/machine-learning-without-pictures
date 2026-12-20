# Checks every number in 05-gradient-descent-and-optimisers/03-the-learning-rate.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def path(rate, steps, w=0.0):
    out = [w]
    for _ in range(steps):
        w = w - rate * 2 * (w - 3)
        out.append(w)
    return out


for_text = (0.01, 0.1, 0.5, 0.9, 1.0, 1.1)
check("first five weights", [[r(v, 2) for v in path(a, 5)] for a in for_text],[0, 0.06, 0.12, 0.18, 0.23, 0.29, 0, 0.6, 1.08, 1.46, 1.77, 2.02, 0, 3, 3, 3, 3, 3, 0, 5.4, 1.08, 4.54, 1.77, 3.98, 0, 6, 0, 6, 0, 6, 0, 6.6, -1.32, 8.18, -3.22, 10.46])
check("multipliers", [r(1 - 2 * a, 2) for a in for_text],[0.98, 0.8, 0, -0.8, -1, -1.2])
check("after 20 steps, distance from 3", [r(abs(path(a, 20)[-1] - 3), 3) for a in for_text],[2.003, 0.035, 0, 0.035, 3, 115.013])
check("limit for bending 2, 50, 1", [2 / 2, 2 / 50, 2 / 1],[1, 0.04, 2])
w = [0.0]
def finder():
    v, rate, out = 0.0, 0.001, []
    for _ in range(8):
        out.append((r(rate, 4), r((v - 3) ** 2, 2)))
        v = v - rate * 2 * (v - 3)
        rate *= 3
    return out
check("rate finder", [list(t) for t in finder()],[0.001, 9, 0.003, 8.96, 0.009, 8.86, 0.027, 8.54, 0.081, 7.64, 0.243, 5.37, 0.729, 1.42, 2.187, 0.3])
check("check yourself", [2 / 10, r(1 - 0.25 * 10, 2)],[0.2, -1.5])

finish()
