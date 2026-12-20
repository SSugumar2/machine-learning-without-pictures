# Checks every number in 20-reinforcement-learning/08-policy-gradient.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
REWARD = [1.0, 3.0]          # average reward of two actions


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


theta = np.array([0.0, 0.0])
p = softmax(theta)
check("starting chances", p.tolist(),[0.5, 0.5])
grad_logp_a1 = np.array([0.0, 1.0]) - p
check("gradient of log chance of action 2", grad_logp_a1.tolist(),[-0.5, 0.5])
check("REINFORCE step for action 2 with return 3, rate 0.1", (theta + 0.1 * 3.0 * grad_logp_a1).tolist(),[-0.15, 0.15])
check("with a baseline of 2: step uses 3 - 2", (theta + 0.1 * (3.0 - 2.0) * grad_logp_a1).tolist(),[-0.05, 0.05])
eps = 1e-6
check("nudge test of d log p(action 2) / d theta", [r((math.log(softmax(theta + eps * np.eye(2)[j])[1]) - math.log(softmax(theta - eps * np.eye(2)[j])[1])) / (2 * eps), 4) for j in range(2)],[-0.5, 0.5])
rng = np.random.default_rng(0)
acts = rng.integers(0, 2, 20000)
gs = np.array(REWARD)[acts] + rng.normal(0, 1, 20000)
part = np.where(acts == 1, 0.5, -0.5)
check("spread of one-sample step estimates (theta 2 part): no baseline, baseline 2", [r(float((gs * part).std()), 3), r(float(((gs - 2) * part).std()), 3)], [1.118, 0.498])
check("their averages, the same direction", [r(float((gs * part).mean()), 2), r(float(((gs - 2) * part).mean()), 2)], [0.5, 0.5])


def train(baseline, steps=300, rate=0.05):
    th, avg, probs = np.zeros(2), 0.0, []
    for _ in range(steps):
        pr = softmax(th)
        a = int(rng.choice(2, p=pr))
        g = REWARD[a] + rng.normal(0, 1)
        b = avg if baseline else 0.0
        th = th + rate * (g - b) * (np.eye(2)[a] - pr)
        avg += 0.05 * (g - avg)
        probs.append(pr[1])
    return probs


nb = train(False)
wb = train(True)
check("chance of the better action after 50, 150, 300 steps: no baseline", [r(nb[i], 3) for i in (49, 149, 299)],[0.829, 0.948, 0.98])
check("with a running-average baseline", [r(wb[i], 3) for i in (49, 149, 299)],[0.889, 0.977, 0.992])
check("check yourself", [r(0.5 * 1.0, 2), r(1 - 0.5, 1)],[0.5, 0.5])

finish()
