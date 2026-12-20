# Checks every number in 05-gradient-descent-and-optimisers/07-rmsprop.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def rmsprop(gradients, rate=0.01, memory=0.9, tiny=1e-8):
    average, steps = 0.0, []
    for g in gradients:
        average = memory * average + (1 - memory) * g * g
        steps.append(rate * g / (math.sqrt(average) + tiny))
    return steps


a, seen = 0, []
for _ in range(4):
    a = 0.9 * a + 0.1 * 100
    seen.append(r(a, 2))
check("averages for slopes of 10", seen,[10, 19, 27.1, 34.39])
check("steps for slopes of 10", [r(s, 4) for s in rmsprop([10] * 4)],[0.0316, 0.0229, 0.0192, 0.0171])
check("late steps", [r(rmsprop([10] * 60)[-1], 4), r(rmsprop([0.1] * 60)[-1], 4)],[0.01, 0.01])
change = [10] * 20 + [0.1] * 60
check("slope falls from 10 to 0.1: step 20, 21, 40, 80", [r(rmsprop(change)[k - 1], 5) for k in (20, 21, 40, 80)],[0.01067, 0.00011, 0.00031, 0.00244])
def ada(gs):
    total, out = 0, []
    for g in gs:
        total += g * g
        out.append(0.01 * g / math.sqrt(total))
    return out
check("adagrad in the same case", [r(ada(change)[k - 1], 6) for k in (20, 21, 40, 80)],[0.002236, 2.2e-05, 2.2e-05, 2.2e-05])
check("weights of the memory", [r(0.1 * 0.9 ** k, 4) for k in (0, 1, 2, 10, 20)],[0.1, 0.09, 0.081, 0.0349, 0.0122])
check("half is forgotten after", r(math.log(0.5) / math.log(0.9), 1),6.6)
def ravine(rate, n):
    x, y, ax, ay, out = 10.0, 1.0, 0.0, 0.0, []
    for _ in range(n):
        gx, gy = 2 * x, 50 * y
        ax, ay = 0.9 * ax + 0.1 * gx * gx, 0.9 * ay + 0.1 * gy * gy
        x -= rate * gx / (math.sqrt(ax) + 1e-8)
        y -= rate * gy / (math.sqrt(ay) + 1e-8)
        out.append([r(x), r(y)])
    return out
check("ravine, rate 0.1, steps 1 to 3", ravine(0.1, 3),[9.684, 0.684, 9.458, 0.499, 9.271, 0.369])
check("check yourself", [r(0.9 * 4 + 0.1 * 9, 2), r(0.01 * 3 / math.sqrt(4.5), 4)],[4.5, 0.0141])
check("steps shown", [r(math.sqrt(10), 2), r(10 - 9.684), r(1 - 0.684)], [3.16, 0.316, 0.316])

finish()
