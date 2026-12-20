# Checks every number in 20-reinforcement-learning/09-actor-critic-family.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
V_s, V_next, rwd, g = 2.0, 3.0, 1.0, 0.9
adv = rwd + g * V_next - V_s
check("advantage: r + g V(next) - V(now)", r(adv, 3),1.7)
check("critic update with rate 0.1: new V(now)", r(V_s + 0.1 * adv, 3),2.17)
check("actor step on log chance gradient 0.5, rate 0.1", r(0.1 * adv * 0.5, 4),0.085)


def ppo(ratio, A, eps=0.2):
    return min(ratio * A, max(min(ratio, 1 + eps), 1 - eps) * A)


check("PPO objective, advantage +1, ratios 0.7, 1.0, 1.3", [r(ppo(x, 1.0), 3) for x in (0.7, 1.0, 1.3)],[0.7, 1, 1.2])
check("PPO objective, advantage -1, ratios 0.7, 1.0, 1.3", [r(ppo(x, -1.0), 3) for x in (0.7, 1.0, 1.3)],[-0.8, -1, -1.3])
# DDPG: action a = mu(s) = w s; critic Q(s, a) = -(a - 2)^2 + s
s, w = 1.0, 0.5
a = w * s
dq_da = -2 * (a - 2)
check("DDPG: action, dQ/da, gradient for w = dQ/da * s", [a, dq_da, dq_da * s],[0.5, 3, 3])
pi = np.array([0.7, 0.2, 0.1])
Q = np.array([1.0, 0.5, 0.0])
alpha = 0.2
check("SAC soft value: sum of pi (Q - alpha ln pi)", r(float((pi * (Q - alpha * np.log(pi))).sum()), 4),0.9604)
check("entropy of the policy", r(float(-(pi * np.log(pi)).sum()), 4),0.8018)
check("check yourself", [r(0 + 0.9 * 1 - 1, 2), r(min(1.5 * 2, 1.2 * 2), 1)],[-0.1, 2.4])

finish()
