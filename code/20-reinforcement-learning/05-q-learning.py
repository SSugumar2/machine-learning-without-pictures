# Checks every number in 20-reinforcement-learning/05-q-learning.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


from gridworld import ACTIONS, END, GOAL, STATES, TRAP, WALL, move

import random
G, ALPHA, EPS = 0.9, 0.5, 0.2
ORDER = list(ACTIONS)
Q = {(s, a): 0.0 for s in STATES for a in ORDER}
rng = random.Random(0)
trace = []
for ep in range(300):
    s = (3, 1)
    while s not in END:
        a = rng.choice(ORDER) if rng.random() < EPS else max(ORDER, key=lambda x: Q[(s, x)])
        nxt, rw = move(s, a)
        best = 0.0 if nxt in END else max(Q[(nxt, x)] for x in ORDER)
        old = Q[(s, a)]
        Q[(s, a)] += ALPHA * (rw + G * best - old)
        if len(trace) < 4:
            trace.append([list(s), a, rw, r(old, 3), r(best, 3), r(Q[(s, a)], 3)])
        s = nxt
check("first four updates: room, action, reward, old Q, best next Q, new Q", trace,[3, 1, 'up', -1, 0, 0, -0.5, 2, 1, 'up', -1, 0, 0, -0.5, 1, 1, 'up', -1, 0, 0, -0.5, 1, 1, 'down', -1, 0, 0, -0.5])
order = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2), (3, 3), (3, 4)]
check("best action in each room after 300 episodes", [max(ORDER, key=lambda x: Q[(s, x)]) for s in order],['right', 'right', 'right', 'down', 'up', 'right', 'right', 'up', 'left'])
check("Q of the best action in each room", [r(max(Q[(s, x)] for x in ORDER), 2) for s in order],[2.95, 8, 10, 1.81, 8, 3.12, 4.58, 6.2, 4.58])
check("update by hand: old 2, reward -1, best next 5, alpha 0.5, discount 0.9", 2 + 0.5 * (-1 + 0.9 * 5 - 2),2.75)
check("check yourself", [0 + 0.5 * (10 + 0 - 0), 4 + 0.5 * (-1 + 0.9 * 6 - 4)],[5, 4.2])

finish()
