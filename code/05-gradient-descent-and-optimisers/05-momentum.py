# Checks every number in 05-gradient-descent-and-optimisers/05-momentum.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def momentum(gradient, weights, rate, memory, steps):
    speed = [0.0] * len(weights)
    path = [tuple(weights)]
    for _ in range(steps):
        slopes = gradient(*weights)
        speed = [memory * v + g for v, g in zip(speed, slopes)]
        weights = [w - rate * v for w, v in zip(weights, speed)]
        path.append(tuple(weights))
    return path


def nesterov(gradient, weights, rate, memory, steps):
    speed = [0.0] * len(weights)
    path = [tuple(weights)]
    for _ in range(steps):
        ahead = [w - rate * memory * v for w, v in zip(weights, speed)]
        slopes = gradient(*ahead)
        speed = [memory * v + g for v, g in zip(speed, slopes)]
        weights = [w - rate * v for w, v in zip(weights, speed)]
        path.append(tuple(weights))
    return path


v, out = 0, []
for _ in range(5):
    v = 0.9 * v + 1
    out.append(r(v, 4))
check("speed on a steady slope", out,[1, 1.9, 2.71, 3.439, 4.0951])
check("limit", [r(1 / (1 - 0.9)), r(1 / (1 - 0.99)), r(1 / (1 - 0.5))],[10, 100, 2])
v, out = 0, []
for g in (1, -1, 1, -1, 1, -1):
    v = 0.9 * v + g
    out.append(r(v, 3))
check("speed on a zigzag", out,[1, -0.1, 0.91, -0.181, 0.837, -0.247])
one = lambda w: (2 * (w - 3),)
p = [q[0] for q in momentum(one, [0.0], 0.1, 0.9, 60)]
check("one knob", [r(x, 3) for x in p[:7]],[0, 0.6, 1.62, 2.814, 3.926, 4.741, 5.127])
s, w, rows = 0.0, 0.0, []
for _ in range(4):
    g = 2 * (w - 3)
    s = 0.9 * s + g
    w -= 0.1 * s
    rows.append([r(g), r(s), r(w)])
check("one knob, slope, speed, weight", rows,[-6, -6, 0.6, -4.8, -10.2, 1.62, -2.76, -11.94, 2.814, -0.372, -11.118, 3.926])
check("highest point and late value", [r(max(p)), r(p[60])],[5.127, 3.109])
n = [q[0] for q in nesterov(one, [0.0], 0.1, 0.9, 60)]
check("nesterov", [[r(x, 3) for x in n[:7]], r(max(n)), r(n[60])],[0, 0.6, 1.512, 2.466, 3.26, 3.78, 3.998, 3.998, 3])
cost = lambda x, y: x * x + 25 * y * y
rav = lambda x, y: (2 * x, 50 * y)
def cost_after(method, rate, memory, k):
    return r(cost(*method(rav, [10.0, 1.0], rate, memory, k)[-1]), 4)
check("ravine costs after 10, 50, 100: plain", [cost_after(momentum, 0.02, 0, k) for k in (10, 50, 100)],[44.2002, 1.687, 0.0285])
check("ravine costs after 10, 50, 100: momentum", [cost_after(momentum, 0.02, 0.7, k) for k in (10, 50, 100)],[6.6442, 0, 0])
check("ravine costs after 10, 50, 100: nesterov", [cost_after(nesterov, 0.02, 0.7, k) for k in (10, 50, 100)],[8.1086, 0, 0])
check("check yourself", [r(1 / (1 - 0.8)), 0.5 * 4 + 2],[5, 4])
check("steps shown", [r(0.9 ** 2), r(0.1 * 10.2), r(0.6 + 0.1 * 4.8)], [0.81, 1.02, 1.08])

finish()
