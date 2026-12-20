# Checks every number in 20-reinforcement-learning/04-monte-carlo-and-temporal-difference-learning.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


# a corridor of rooms A to E; start at C; reaching the right end gives 1, the left end 0
ROOMS = "ABCDE"
EPISODES = [["C", "D", "E", "right"], ["C", "B", "A", "left"], ["C", "D", "C", "D", "E", "right"]]
TRUE = {k: (i + 1) / 6 for i, k in enumerate(ROOMS)}
check("true values", [r(TRUE[k], 3) for k in ROOMS],[0.167, 0.333, 0.5, 0.667, 0.833])


def mc(episodes, alpha=0.5):
    V = {k: 0.5 for k in ROOMS}
    for ep in episodes:
        g = 1.0 if ep[-1] == "right" else 0.0
        for s in ep[:-1]:
            V[s] += alpha * (g - V[s])
    return V


def td(episodes, alpha=0.5):
    V = {k: 0.5 for k in ROOMS}
    for ep in episodes:
        for s, nxt in zip(ep[:-1], ep[1:]):
            if nxt in ("left", "right"):
                target = 1.0 if nxt == "right" else 0.0
            else:
                target = V[nxt]
            V[s] += alpha * (target - V[s])
    return V


check("Monte Carlo after episode 1", [r(v, 4) for v in mc(EPISODES[:1]).values()],[0.5, 0.5, 0.75, 0.75, 0.75])
check("TD(0) after episode 1", [r(v, 4) for v in td(EPISODES[:1]).values()],[0.5, 0.5, 0.5, 0.5, 0.75])
check("Monte Carlo after all three", [r(v, 4) for v in mc(EPISODES).values()],[0.25, 0.25, 0.8438, 0.9375, 0.875])
check("TD(0) after all three", [r(v, 4) for v in td(EPISODES).values()],[0.25, 0.5, 0.5, 0.625, 0.875])
import random
rng = random.Random(0)


def episode():
    s, out = 2, []
    while 0 <= s <= 4:
        out.append(ROOMS[s])
        s += rng.choice((-1, 1))
    return out + ["right" if s == 5 else "left"]


many = [episode() for _ in range(300)]
err = lambda V: sum((V[k] - TRUE[k]) ** 2 for k in ROOMS) / 5
check("average squared error after 300 episodes, alpha 0.05: Monte Carlo, TD", [r(err(mc(many, 0.05)), 4), r(err(td(many, 0.05)), 4)],[0.0312, 0.0011])
check("check yourself", [0.5 + 0.1 * (1 - 0.5), 0.5 + 0.1 * (0 + 0.6 - 0.5)],[0.55, 0.51])

finish()
