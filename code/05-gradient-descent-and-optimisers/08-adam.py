# Checks every number in 05-gradient-descent-and-optimisers/08-adam.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def adam(slope, w, steps, rate=0.1, b1=0.9, b2=0.999, tiny=1e-8):
    m, v, rows = 0.0, 0.0, []
    for t in range(1, steps + 1):
        g = slope(w)
        m = b1 * m + (1 - b1) * g           # memory of the slopes
        v = b2 * v + (1 - b2) * g * g       # memory of their squares
        m_fair = m / (1 - b1 ** t)          # repair the cold start
        v_fair = v / (1 - b2 ** t)
        w = w - rate * m_fair / (math.sqrt(v_fair) + tiny)
        rows.append((g, m, v, m_fair, v_fair, w))
    return rows


slope = lambda w: 2 * (w - 3)
rows = adam(slope, 0.0, 300)
for_text = [[r(x, 4) for x in row] for row in rows[:3]]
check("steps 1 to 3", for_text,[-6, -0.6, 0.036, -6, 36, 0.1, -5.8, -1.12, 0.0696, -5.8947, 34.8194, 0.1999, -5.6002, -1.568, 0.1009, -5.7861, 33.6659, 0.2996])
check("later weights", [r(rows[k - 1][5]) for k in (10, 20, 30, 40, 50, 100, 200, 300)],[0.986, 1.881, 2.58, 3.008, 3.169, 2.981, 3, 3])
check("highest weight", r(max(row[5] for row in rows)),3.177)
check("without repair, first step", [r(0.1 * 0.6 / math.sqrt(0.036), 4)],0.3162)
check("repair factors for m", [r(1 / (1 - 0.9 ** t), 3) for t in (1, 2, 3, 10, 50)],[10, 5.263, 3.69, 1.535, 1.005])
check("repair factors for v", [r(1 / (1 - 0.999 ** t), 1) for t in (1, 2, 10, 1000)],[1000, 500.3, 100.5, 1.6])
first = lambda g0: r(-adam(lambda w: g0, 0.0, 1)[0][5], 4)
check("first step for slopes 1000, 6, 0.001", [first(1000), first(6), first(0.001)],[0.1, 0.1, 0.1])
def noisy(gs):
    m, v = 0.0, 0.0
    for t, g in enumerate(gs, 1):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
    return r(0.1 * (m / (1 - 0.9 ** t)) / math.sqrt(v / (1 - 0.999 ** t)), 4)
check("steady and zigzag slopes, step 50", [noisy([5] * 50), noisy([5, -5] * 25)],[0.1, -0.0053])
check("check yourself", [r(0.1 * 2 / (1 - 0.9), 3), r(0.001 * 1, 4)],[2, 0.001])
check("steps shown", [r(1 - 0.9 ** 2), r(1 - 0.9 ** 3), r(0.9 ** 3)], [0.19, 0.271, 0.729])

finish()
