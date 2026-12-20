# Checks every number in 14-backpropagation/05-through-softmax-and-cross-entropy.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


Z = [2.0, 1.0, 0.1]
Y = [0, 1, 0]


def softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    return [v / sum(e) for v in e]


def loss(z):
    return -sum(t * math.log(p) for t, p in zip(Y, softmax(z)))


p = softmax(Z)
check("softmax", [r(v, 4) for v in p],[0.659, 0.2424, 0.0986])
check("loss: -ln of the right class's chance", r(loss(Z), 4),1.417)
check("gradient p - y", [r(a - b, 4) for a, b in zip(p, Y)],[0.659, -0.7576, 0.0986])


def nudge_i(i):
    def f(v):
        z = Z[:]
        z[i] = v
        return loss(z)
    return nudge(f, Z[i])


check("nudge test for each score", [r(nudge_i(i), 4) for i in range(3)],[0.659, -0.7576, 0.0986])
check("gradients add to 0", r(sum(a - b for a, b in zip(p, Y)), 6),0)
# the long way: softmax slope table, then times the loss slope
J = [[p[i] * ((1 if i == j else 0) - p[j]) for j in range(3)] for i in range(3)]
dL_dp = [-t / q for t, q in zip(Y, p)]
long = [sum(dL_dp[i] * J[i][j] for i in range(3)) for j in range(3)]
check("softmax slope table (Jacobian), row by row", [r(v, 4) for row in J for v in row],[0.2247, -0.1598, -0.065, -0.1598, 0.1837, -0.0239, -0.065, -0.0239, 0.0889])
check("dL/dp", [r(v, 4) for v in dL_dp],[0, -4.1249, 0])
check("long way gives the same", [r(v, 4) for v in long],[0.659, -0.7576, 0.0986])
check("binary: sigmoid and cross-entropy, gradient p - y at z 0.5, y 1", [r(1 / (1 + math.exp(-0.5)) - 1, 4), r(nudge(lambda v: -math.log(1 / (1 + math.exp(-v))), 0.5), 4)],[-0.3775, -0.3775])
check("check yourself", [r(0.7 - 1, 1), 0.2, 0.1],[-0.3, 0.2, 0.1])

finish()
