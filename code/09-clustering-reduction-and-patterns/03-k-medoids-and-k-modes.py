# Checks every number in 09-clustering-reduction-and-patterns/03-k-medoids-and-k-modes.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


VALUES = [1, 2, 3, 4, 100]


def total(m, vals=VALUES):
    return sum(abs(v - m) for v in vals)


check("mean", sum(VALUES) / 5,22)
check("total distance from each value as the centre", [total(v) for v in VALUES],[105, 102, 101, 102, 390])
check("medoid", min(VALUES, key=total),3)
# PAM swap on points of a line, k = 2
P = [1, 2, 3, 8, 9, 30]


def pam_cost(meds):
    return sum(min(abs(p - m) for m in meds) for p in P)


start = [1, 2]
check("cost of start medoids 1 and 2", pam_cost(start),42)
swaps = sorted(((pam_cost([m for m in start if m != out] + [new]), out, new) for out in start for new in P if new not in start))
check("best swap: cost, out, in", list(swaps[0]),[15, 1, 30])
meds = [2, 8]
best = min(((pam_cost([m for m in meds if m != out] + [new]), out, new) for out in meds for new in P if new not in meds))
check("from 2 and 8, best swap cost against current", [best[0], pam_cost(meds)],[15, 25])
check("k-means centres from the same groups (1,2,3) and (8,9,30)", [2, r((8 + 9 + 30) / 3, 2)],[2, 15.67])
# k-modes
ROWS = [("red", "small", "round"), ("red", "large", "round"), ("blue", "small", "round"),
        ("blue", "large", "square"), ("green", "large", "square"), ("blue", "large", "square")]


def mismatch(a, b):
    return sum(x != y for x, y in zip(a, b))


def mode(rows):
    return tuple(max(sorted(set(c)), key=c.count) for c in zip(*rows))


check("mismatches of row 1 with each row", [mismatch(ROWS[0], b) for b in ROWS],[0, 1, 1, 3, 3, 3])
check("mode of rows 1 to 3", list(mode(ROWS[:3])),['red', 'small', 'round'])
check("mode of rows 4 to 6", list(mode(ROWS[3:])),['blue', 'large', 'square'])
modes = [mode(ROWS[:3]), mode(ROWS[3:])]
check("each row's group", [min(range(2), key=lambda k: mismatch(rw, modes[k])) for rw in ROWS],[0, 0, 0, 1, 1, 1])
check("total mismatches", sum(min(mismatch(rw, m) for m in modes) for rw in ROWS),3)
check("check yourself", [min([5, 6, 50], key=lambda m: total(m, [5, 6, 50])), r((5 + 6 + 50) / 3, 2)],[6, 20.33])

finish()
