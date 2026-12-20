# Checks every number in 20-reinforcement-learning/01-agent-states-actions-and-rewards.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


from gridworld import ACTIONS, END, GOAL, STATES, TRAP, WALL, move

check("rooms (states), actions, ending rooms", [len(STATES), len(ACTIONS), len(END)],[11, 4, 2])
check("from (3, 1): up, right, left (into the edge)", [list(move((3, 1), "up")), list(move((3, 1), "right")), list(move((3, 1), "left"))],[2, 1, -1, 3, 2, -1, 3, 1, -1])
check("from (1, 3) going right reaches the goal", list(move((1, 3), "right")),[1, 4, 10])
check("from (1, 2) going down bumps the wall", list(move((1, 2), "down")),[1, 2, -1])
path = [((3, 1), "up"), ((2, 1), "up"), ((1, 1), "right"), ((1, 2), "right"), ((1, 3), "right")]
rewards = [move(s, a)[1] for s, a in path]
check("rewards along the short path", rewards,[-1, -1, -1, -1, 10])


def ret(rs, g):
    return sum(rw * g ** k for k, rw in enumerate(rs))


check("return with discount 1, 0.9, 0.5", [ret(rewards, 1), r(ret(rewards, 0.9), 4), r(ret(rewards, 0.5), 4)],[6, 3.122, -1.25])
check("a reward of 10 that arrives 20 steps later, discount 0.9", r(10 * 0.9 ** 20, 4),1.2158)
check("check yourself", [1 + 0.5 * 2 + 0.25 * 4, r(1 / (1 - 0.9), 1)],[3, 10])

finish()
