# Checks every number in 05-gradient-descent-and-optimisers/06-adagrad-and-adadelta.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def adagrad(gradients, rate=0.1, tiny=1e-8):
    total, steps = 0.0, []
    for g in gradients:
        total += g * g
        steps.append(rate * g / (math.sqrt(total) + tiny))
    return steps


def adadelta(gradients, memory=0.9, tiny=1e-6):
    slopes, moves, steps = 0.0, 0.0, []
    for g in gradients:
        slopes = memory * slopes + (1 - memory) * g * g
        move = math.sqrt(moves + tiny) / math.sqrt(slopes + tiny) * g
        moves = memory * moves + (1 - memory) * move * move
        steps.append(move)
    return steps


check("totals for slopes of 10", [100, 200, 300, 400],[100, 200, 300, 400])
check("steps, slope 10", [r(s, 4) for s in adagrad([10] * 4)],[0.1, 0.0707, 0.0577, 0.05])
check("steps, slope 0.1", [r(s, 4) for s in adagrad([0.1] * 4, tiny=0)],[0.1, 0.0707, 0.0577, 0.05])
check("plain steps", [0.1 * 10, r(0.1 * 0.1)],[1, 0.01])
common = adagrad([1] * 8)
rare = adagrad([0, 0, 0, 1, 0, 0, 0, 1])
check("common feature, steps 4 and 8", [r(common[3], 4), r(common[7], 4)],[0.05, 0.0354])
check("rare feature, steps 4 and 8", [r(rare[3], 4), r(rare[7], 4)],[0.1, 0.0707])
check("after 100 and 10000 steps", [r(0.1 / math.sqrt(100), 4), r(0.1 / math.sqrt(10000), 4)],[0.01, 0.001])
check("adadelta, slope 10", [r(s, 5) for s in adadelta([10] * 4)],[0.00316, 0.00324, 0.0033, 0.00334])
check("adadelta, slope 0.1", [r(s, 5) for s in adadelta([0.1] * 4)],[0.00316, 0.00324, 0.0033, 0.00334])
def run(method_steps, n):
    w, total = 0.0, 0.0
    for _ in range(n):
        g = 2 * (w - 3)
        total += g * g
        w -= 0.1 * g / (math.sqrt(total) + 1e-8)
    return r(w)
check("adagrad on the valley", [run(None, n) for n in (1, 2, 3, 10, 100, 1000)],[0.1, 0.17, 0.226, 0.485, 1.605, 2.968])
check("check yourself", [r(0.1 * 4 / math.sqrt(9 + 16), 3)],0.08)

finish()
