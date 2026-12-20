# Checks every number in 05-gradient-descent-and-optimisers/11-second-order-methods.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def newton(slope, bending, w, steps):
    path = [w]
    for _ in range(steps):
        w = w - slope(w) / bending(w)
        path.append(w)
    return path


def secant(slope, w_old, w, steps):
    """Quasi-Newton with one knob: guess the bending from two slopes."""
    path = [w_old, w]
    for _ in range(steps):
        guess = (slope(w) - slope(w_old)) / (w - w_old)
        w_old, w = w, w - slope(w) / guess
        path.append(w)
    return path


slope = lambda w: math.exp(w) - 2
bend = lambda w: math.exp(w)
check("lowest point", r(math.log(2), 5),0.69315)
check("newton", [r(w, 5) for w in newton(slope, bend, 0.0, 4)],[0, 1, 0.73576, 0.69404, 0.69315])
check("slopes and bendings", [[r(slope(w), 4), r(bend(w), 4)] for w in newton(slope, bend, 0.0, 2)],[-1, 1, 0.7183, 2.7183, 0.0871, 2.0871])
g, out = 0.0, []
for _ in range(20):
    g -= 0.1 * slope(g)
    out.append(g)
check("gradient descent, rate 0.1, steps 4 and 20", [r(out[3], 4), r(out[19], 4)],[0.3378, 0.6807])
check("secant", [r(w, 5) for w in secant(slope, 0.0, 1.0, 4)],[0, 1, 0.58198, 0.67669, 0.69408, 0.69314])
check("ravine in one step", [10 - (2 * 10) / 2, 1 - 50 / 50],[0, 0])
hill = newton(lambda w: 4 * w ** 3 - 8 * w + 1, lambda w: 12 * w * w - 8, 0.3, 4)
check("newton on two valleys, start 0.3", [r(w, 3) for w in hill],[0.3, 0.113, 0.126, 0.126, 0.126])
check("slope and bending at 0.3", [r(4 * 0.3 ** 3 - 8 * 0.3 + 1, 3), r(12 * 0.09 - 8, 2)],[-1.292, -6.92])
check("numbers to store", [10 ** 6 * 10 ** 6, 2 * 10 * 10 ** 6],[1000000000000, 20000000])


def conjugate_gradient(start):
    """Lowest point of x^2 + 25y^2."""
    H = (2.0, 50.0)
    p = list(start)
    left = [-h * v for h, v in zip(H, p)]
    way = left[:]
    path = [tuple(p)]
    for _ in range(2):
        hw = [h * d for h, d in zip(H, way)]
        size = sum(a * a for a in left)
        far = size / sum(a * b for a, b in zip(way, hw))
        p = [a + far * b for a, b in zip(p, way)]
        left = [a - far * b for a, b in zip(left, hw)]
        mix = sum(a * a for a in left) / size
        way = [a + mix * b for a, b in zip(left, way)]
        path.append(tuple(p))
    return path


check("conjugate gradient", [[r(v, 3) for v in p] for p in conjugate_gradient((10.0, 1.0))],[10, 1, 9.539, -0.153, 0, 0])
kl = lambda p, q: p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
check("same change of 0.01, different meaning", [r(kl(0.5, 0.51), 5), r(kl(0.98, 0.99), 5)],[0.0002, 0.00391])
check("fisher", [r(1 / (0.5 * 0.5), 1), r(1 / (0.98 * 0.02), 1)],[4, 51])
check("check yourself", [4 - 12 / 6],2)
check("steps shown", [r(0.7183 / 2.7183, 4), r(0.00391 / 0.0002, 0)], [0.2642, 20])

finish()
