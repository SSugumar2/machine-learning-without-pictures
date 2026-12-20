# Checks every number in 08-trees-and-ensembles/03-regression-tree.md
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


check("mean and sse of all", [mean(PRICE), sse(PRICE)],[10.375, 175.875])
cuts = [(a + b) / 2 for a, b in zip(SIZE, SIZE[1:])]
check("sse after each cut", [r(sse(PRICE[:i + 1]) + sse(PRICE[i + 1:]), 3) for i in range(7)],[142.857, 112.5, 53.867, 4.75, 73.2, 130.5, 151.429])
check("best cut", list(best_cut(SIZE, PRICE)),[4.5, 4.75])
check("leaf means after one cut", [mean(PRICE[:4]), mean(PRICE[4:])],[5.75, 15])
check("variance drop", [r(sse(PRICE) / 8), r((sse(PRICE[:4]) + sse(PRICE[4:])) / 8), r((sse(PRICE) - sse(PRICE[:4]) - sse(PRICE[4:])) / 8)],[21.984, 0.594, 21.391])
check("best cut on the left part and on the right part", [list(best_cut(SIZE[:4], PRICE[:4])), list(best_cut(SIZE[4:], PRICE[4:]))],[3.5, 0.6666666667, 6.5, 1])
check("four leaf means", [mean(PRICE[:3]), mean(PRICE[3:4]), mean(PRICE[4:6]), mean(PRICE[6:])],[5.3333333333, 7, 15.5, 14.5])


def predict(x):
    if x <= 4.5:
        return 5.333333333333333 if x <= 3.5 else 7
    return 15.5 if x <= 6.5 else 14.5


check("predictions at 0, 3.9, 4.6, 100", [r(predict(x)) for x in (0, 3.9, 4.6, 100)],[5.333, 7, 15.5, 14.5])
check("training sse depth 1 and depth 2", [r(sse(PRICE[:4]) + sse(PRICE[4:])), r(sum((predict(x) - y) ** 2 for x, y in zip(SIZE, PRICE)))],[4.75, 1.667])
from sklearn.tree import DecisionTreeRegressor
t = DecisionTreeRegressor(max_depth=2).fit([[x] for x in SIZE], PRICE)
check("same as scikit-learn", [[r(v, 1) for v in sorted(t.tree_.threshold) if v > 0], [r(v) for v in t.predict([[0], [3.9], [4.6], [100]])]],[3.5, 4.5, 6.5, 5.333, 7, 15.5, 14.5])
check("check yourself", [mean([10, 20]), sse([10, 20])],[15, 50])

finish()
