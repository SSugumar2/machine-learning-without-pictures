# Checks every number in 20-reinforcement-learning/03-value-functions-and-the-bellman-equation.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


from gridworld import ACTIONS, END, GOAL, STATES, TRAP, WALL, move

G = 0.9


def backup(V, s):
    return max(rw + (0 if nxt in END else G * V[nxt]) for nxt, rw in (move(s, a) for a in ACTIONS))


V = {s: 0.0 for s in STATES}
hist = []
for k in range(50):
    V = {s: 0.0 if s in END else backup(V, s) for s in STATES}
    if k in (0, 1, 2, 49):
        hist.append(V)
order = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2), (3, 3), (3, 4)]
check("value after 1, 2, 3 sweeps, rooms in the listed order", [[r(h[s], 3) for s in order] for h in hist[:3]],[-1, -1, 10, -1, -1, -1, -1, -1, -1, -1.9, 8, 10, -1.9, 8, -1.9, -1.9, -1.9, -1.9, 6.2, 8, 10, -2.71, 8, -2.71, -2.71, 6.2, -2.71])
check("value after 50 sweeps", [r(hist[3][s], 3) for s in order],[6.2, 8, 10, 4.58, 8, 3.122, 4.58, 6.2, 4.58])
check("Bellman by hand at (1, 3): best of right (10), left (-1 + 0.9 V(1, 2)), ...", [10.0, r(-1 + 0.9 * hist[3][(1, 2)], 3)],[10, 6.2])
policy = {s: max(ACTIONS, key=lambda a: (lambda n, rw: rw + (0 if n in END else G * hist[3][n]))(*move(s, a))) for s in order}
check("best action in each room", [policy[s] for s in order],['right', 'right', 'right', 'up', 'up', 'up', 'right', 'up', 'left'])
# policy iteration
pol = {s: "left" for s in order}
for it in range(10):
    Vp = {s: 0.0 for s in STATES}
    for _ in range(200):
        Vp = {s: 0.0 if s in END else (lambda n, rw: rw + (0 if n in END else G * Vp[n]))(*move(s, pol[s])) for s in STATES}
    newpol = {s: max(ACTIONS, key=lambda a: (lambda n, rw: rw + (0 if n in END else G * Vp[n]))(*move(s, a))) for s in order}
    if newpol == pol:
        break
    pol = newpol
check("policy iteration: rounds needed, same policy as value iteration", [it + 1, pol == policy],[5, True])
check("check yourself", [-1 + 0.9 * 5, max(10.0, -1 + 0.9 * 7)],[3.5, 10])

finish()
