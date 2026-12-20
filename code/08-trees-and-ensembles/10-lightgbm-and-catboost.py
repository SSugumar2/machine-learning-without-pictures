# Checks every number in 08-trees-and-ensembles/10-lightgbm-and-catboost.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


SIZE = [1, 2, 3, 4, 5, 6, 7, 8]
PRICE = [5, 6, 5, 7, 15, 16, 14, 15]


def mean(v):
    return sum(v) / len(v)


def sse(v):
    m = mean(v)
    return sum((y - m) ** 2 for y in v)


def best_cut(xs, ys):
    """Try every cut between neighbouring x values; return (cut, sse after)."""
    pairs = sorted(zip(xs, ys))
    best = None
    for i in range(1, len(pairs)):
        cut = (pairs[i - 1][0] + pairs[i][0]) / 2
        left = [y for x, y in pairs if x <= cut]
        right = [y for x, y in pairs if x > cut]
        total = sse(left) + sse(right)
        if best is None or total < best[1] - 1e-12:
            best = (cut, total)
    return best

check("level-wise: leaves at depth 1, 2, 3, 10", [2 ** d for d in (1, 2, 3, 10)],[2, 4, 8, 1024])
left, right = PRICE[:4], PRICE[4:]
check("best drop in error inside left and inside right", [r(sse(left) - best_cut(SIZE[:4], left)[1]), r(sse(right) - best_cut(SIZE[4:], right)[1])],[2.083, 1])
check("leaf-wise with 3 leaves: leaf means", [r(mean(PRICE[:3])), mean(PRICE[3:4]), mean(PRICE[4:])],[5.333, 7, 15])
check("training sse: 2 leaves, leaf-wise 3, level-wise 4", [sse(left) + sse(right), r(sse(PRICE[:3]) + sse(right)), r(sse(PRICE[:3]) + sse(PRICE[4:6]) + sse(PRICE[6:]))],[4.75, 2.667, 1.667])
import lightgbm as lgb
import numpy as np
m = lgb.LGBMRegressor(n_estimators=1, learning_rate=1, num_leaves=3, min_child_samples=1, min_data_in_bin=1, reg_lambda=0, verbose=-1)
m.fit(np.array(SIZE, float).reshape(-1, 1), PRICE)
check("same as lightgbm", [r(v) for v in m.predict(np.array(SIZE, float).reshape(-1, 1))],[5.333, 5.333, 5.333, 7, 15, 15, 15, 15])
# histograms
COL = [1.2, 3.7, 2.2, 8.9, 5.1, 6.4, 0.3, 9.8]
s = sorted(COL)
edges = [(s[1] + s[2]) / 2, (s[3] + s[4]) / 2, (s[5] + s[6]) / 2]
check("sorted column", s,[0.3, 1.2, 2.2, 3.7, 5.1, 6.4, 8.9, 9.8])
check("edges for 4 bins of 2 values", [r(e, 2) for e in edges],[1.7, 4.4, 7.65])
check("bin of each value", [sum(v > e for e in edges) for v in COL],[0, 1, 1, 3, 2, 2, 0, 3])
check("cuts to try: exact, with 4 bins; with a million rows and 255 bins", [len(COL) - 1, 3, 10 ** 6 - 1, 254],[7, 3, 999999, 254])
# GOSS
GRAD = [9, -8, 1, 0.5, -0.5, 2, -1, 0.2, 0.3, -0.4]
big = sorted(range(10), key=lambda i: -abs(GRAD[i]))[:2]
rest = [i for i in range(10) if i not in big]
picked = [rest[1], rest[6]]
w = (1 - 0.2) / 0.2
check("kept large gradients", [GRAD[i] for i in big],[9, -8])
check("two picked small ones", [GRAD[i] for i in picked],[0.5, 0.3])
check("weight of the small ones", w,4)
check("estimated and true sum of small gradients", [r(w * sum(GRAD[i] for i in picked), 2), r(sum(GRAD[i] for i in rest), 2)],[3.2, 2.1])
from itertools import combinations
pairs = list(combinations(rest, 2))
check("average estimate over all 28 possible pairs", [len(pairs), r(sum(w * (GRAD[i] + GRAD[j]) for i, j in pairs) / len(pairs), 2)],[28, 2.1])
check("rows used", len(big) + len(picked),4)
# CatBoost ordered target statistics
CITY = ["Pune", "Delhi", "Pune", "Pune", "Delhi", "Pune"]
BOUGHT = [1, 0, 0, 1, 1, 0]
PRIOR, A = 0.5, 1


def ordered(cities, ys):
    out = []
    for i, c in enumerate(cities):
        seen = [y for cc, y in zip(cities[:i], ys[:i]) if cc == c]
        out.append((sum(seen) + A * PRIOR) / (len(seen) + A))
    return out


check("ordered encoding", [r(v) for v in ordered(CITY, BOUGHT)],[0.5, 0.5, 0.75, 0.5, 0.25, 0.625])
plain = {c: sum(y for cc, y in zip(CITY, BOUGHT) if cc == c) / CITY.count(c) for c in set(CITY)}
check("plain mean encoding: Pune, Delhi", [plain["Pune"], plain["Delhi"]],[0.5, 0.5])
check("one-off city with plain encoding: its own answer", [sum([1]) / 1, sum([0]) / 1],[1, 0])
check("check yourself", [(2 + 0.5) / (3 + 1), 2 ** 6],[0.625, 64])

finish()
