# Checks every number in 20-reinforcement-learning/06-sarsa-and-expected-sarsa.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import random
# a cliff: row 3 columns 2 to 5 is a cliff between start (3, 1) and goal (3, 6)
ROWS, COLS = 3, 6
START, GOAL = (3, 1), (3, 6)
CLIFF = {(3, c) for c in range(2, 6)}
ACT = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
ORDER = list(ACT)


def step(s, a):
    nr, nc = s[0] + ACT[a][0], s[1] + ACT[a][1]
    if not (1 <= nr <= ROWS and 1 <= nc <= COLS):
        nr, nc = s
    if (nr, nc) in CLIFF:
        return START, -100.0
    return (nr, nc), -1.0


def pick(Q, s, rng, eps):
    return rng.choice(ORDER) if rng.random() < eps else max(ORDER, key=lambda a: Q[(s, a)])


def learn(kind, episodes=2000, alpha=0.2, eps=0.1, seed=0):
    rng = random.Random(seed)
    Q = {((r_, c), a): 0.0 for r_ in range(1, ROWS + 1) for c in range(1, COLS + 1) for a in ORDER}
    totals = []
    for _ in range(episodes):
        s, a, tot = START, None, 0.0
        a = pick(Q, s, rng, eps)
        while s != GOAL:
            nxt, rw = step(s, a)
            tot += rw
            a2 = pick(Q, nxt, rng, eps)
            if nxt == GOAL:
                target = rw
            elif kind == "q":
                target = rw + max(Q[(nxt, x)] for x in ORDER)
            elif kind == "sarsa":
                target = rw + Q[(nxt, a2)]
            else:
                best = max(ORDER, key=lambda x: Q[(nxt, x)])
                exp = sum(((1 - eps) + eps / 4 if x == best else eps / 4) * Q[(nxt, x)] for x in ORDER)
                target = rw + exp
            Q[(s, a)] += alpha * (target - Q[(s, a)])
            s, a = nxt, a2
        totals.append(tot)
    return Q, totals


def greedy_path(Q):
    s, path = START, [START]
    for _ in range(30):
        if s == GOAL:
            break
        s, _r = step(s, max(ORDER, key=lambda a: Q[(s, a)]))
        path.append(s)
    return path


res = {k: learn(k) for k in ("q", "sarsa", "expected")}
check("greedy path rows visited: Q-learning, SARSA, expected SARSA", [[p[0] for p in greedy_path(res[k][0])] for k in res],[3, 2, 2, 2, 2, 2, 2, 3, 3, 2, 1, 1, 1, 1, 1, 1, 2, 3, 3, 2, 1, 1, 1, 1, 1, 1, 2, 3])
check("greedy path lengths", [len(greedy_path(res[k][0])) - 1 for k in res],[7, 9, 9])
check("average reward per episode while learning, last 500 episodes", [r(sum(res[k][1][-500:]) / 500, 1) for k in res],[-21.1, -12.6, -13])
check("targets by hand: reward -1, next Q values 0, -5, -2, -3, chosen action the third, eps 0.1",
      [-1 + 0, -1 + (-2), r(-1 + (0.925 * 0 + 0.025 * (-5) + 0.025 * (-2) + 0.025 * (-3)), 3)], [-1, -3, -1.25])
check("check yourself", [r(0.9 * 4 + 0.1 * 2, 2)],3.8)

finish()
