# Checks every number in 20-reinforcement-learning/07-deep-q-network.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
from collections import deque
memory = deque(maxlen=5)
for k in range(8):
    memory.append(("s" + str(k), k % 2, -1.0, "s" + str(k + 1)))
check("replay memory keeps the latest 5", [m[0] for m in memory],['s3', 's4', 's5', 's6', 's7'])
rng = np.random.default_rng(0)
check("a random batch of 3 from memory", [memory[i][0] for i in rng.choice(len(memory), 3, replace=False)],['s6', 's7', 's5'])
Q_online_next = np.array([2.0, 5.0, 4.5])
Q_target_next = np.array([3.0, 3.5, 4.0])
rwd, g = 1.0, 0.9
check("DQN target: r + g * max of the target network", r(rwd + g * Q_target_next.max(), 3),4.6)
a_star = int(np.argmax(Q_online_next))
check("double DQN: online network picks action, target network values it", [a_star, r(rwd + g * Q_target_next[a_star], 3)],[1, 4.15])
check("loss if the network said 4.0", [r((4.0 - (rwd + g * Q_target_next.max())) ** 2, 4), r((4.0 - (rwd + g * Q_target_next[a_star])) ** 2, 4)],[0.36, 0.0225])
V, A = 3.0, np.array([1.0, -0.5, 2.5])
check("dueling: Q = V + A - mean(A)", (V + A - A.mean()).tolist(),[3, 1.5, 4.5])
tau = 0.01
check("soft target update with tau 0.01: target 1.0, online 2.0", r((1 - tau) * 1.0 + tau * 2.0, 3),1.01)
check("Atari DQN input: 4 frames of 84 by 84", 4 * 84 * 84,28224)
check("check yourself", [r(0 + 0.99 * 10, 2), 5.0 + 1.0 - 0.0],[9.9, 6])

finish()
