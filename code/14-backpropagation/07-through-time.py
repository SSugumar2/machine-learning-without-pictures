# Checks every number in 14-backpropagation/07-through-time.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


XS = [1.0, 0.5, -1.0]
W, U, TARGET = 0.8, 0.5, 0.2


def run(w, u):
    h = [0.0]
    for x in XS:
        h.append(math.tanh(w * h[-1] + u * x))
    return h


def loss(w, u):
    return 0.5 * (run(w, u)[-1] - TARGET) ** 2


h = run(W, U)
check("hidden states h0 to h3", [r(v, 4) for v in h],[0, 0.4621, 0.5509, -0.0592])
check("loss", r(loss(W, U), 4),0.0336)
# backward through time
dh = h[3] - TARGET
gw, gu = 0.0, 0.0
per_step = []
for t in (3, 2, 1):
    dz = dh * (1 - h[t] ** 2)
    per_step.append((t, r(dz * h[t - 1], 4), r(dz * XS[t - 1], 4)))
    gw += dz * h[t - 1]
    gu += dz * XS[t - 1]
    dh = dz * W
check("contribution of each step to dL/dw and dL/du (step 3, 2, 1)", [list(p) for p in per_step],[3, -0.1423, 0.2583, 2, -0.0665, -0.072, 1, 0, -0.0905])
check("total dL/dw, dL/du", [r(gw, 4), r(gu, 4)],[-0.2088, 0.0958])
check("nudge test", [r(nudge(lambda v: loss(v, U), W), 4), r(nudge(lambda v: loss(W, v), U), 4)],[-0.2088, 0.0958])
check("truncated to 1 step back: dL/dw, dL/du", [per_step[0][1], per_step[0][2]],[-0.1423, 0.2583])
check("truncated to 2 steps back", [r(per_step[0][1] + per_step[1][1], 4), r(per_step[0][2] + per_step[1][2], 4)],[-0.2088, 0.1863])
check("gradient that reaches back 20 steps with w 0.8 and slopes 0.9", r((0.8 * 0.9) ** 20, 5),0.0014)
check("check yourself", [r(0.5 * 0.5 * 0.5, 3)],0.125)

finish()
