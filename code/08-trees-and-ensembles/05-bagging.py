# Checks every number in 08-trees-and-ensembles/05-bagging.md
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
        if pairs[i - 1][0] == pairs[i][0]:
            continue
        cut = (pairs[i - 1][0] + pairs[i][0]) / 2
        left = [y for x, y in pairs if x <= cut]
        right = [y for x, y in pairs if x > cut]
        total = sse(left) + sse(right)
        if best is None or total < best[1] - 1e-12:
            best = (cut, total)
    return best or (pairs[-1][0], sse(ys))

import random


def stump(xs, ys):
    cut, _ = best_cut(xs, ys)
    left = [y for x, y in zip(xs, ys) if x <= cut]
    right = [y for x, y in zip(xs, ys) if x > cut]
    return cut, mean(left), mean(right)


def predict(model, x):
    cut, a, b = model
    return a if x <= cut else b


rng = random.Random(3)
bags = [sorted(rng.randrange(8) for _ in range(8)) for _ in range(3)]
check("bootstrap rows, as row numbers", bags,[0, 1, 2, 3, 4, 5, 7, 7, 2, 2, 3, 3, 3, 6, 7, 7, 0, 0, 0, 1, 2, 4, 4, 6])
check("rows left out of each bag", [[i for i in range(8) if i not in b] for b in bags],[6, 0, 1, 4, 5, 3, 5, 7])
models = [stump([SIZE[i] for i in b], [PRICE[i] for i in b]) for b in bags]
check("each stump: cut, left value, right value", [[m[0], r(m[1], 2), r(m[2], 2)] for m in models],[4.5, 5.75, 15.25, 5.5, 6.2, 14.67, 4, 5.2, 14.67])
check("each stump at size 4", [r(predict(m, 4), 2) for m in models],[5.75, 6.2, 5.2])
check("bagged prediction at size 4", r(sum(predict(m, 4) for m in models) / 3, 2),5.72)
check("single stump on all data at size 4", r(predict(stump(SIZE, PRICE), 4), 2),5.75)
check("chance a row is left out, n 8, 100, 10000", [r((1 - 1 / n) ** n) for n in (8, 100, 10000)],[0.344, 0.366, 0.368])
check("1 over e", r(math.exp(-1)),0.368)


def avg_var(rho, b):
    return rho + (1 - rho) / b


check("variance of the average, rho 0.5: 1, 10, 100 models", [avg_var(0.5, b) for b in (1, 10, 100)],[1, 0.55, 0.505])
check("variance of the average, rho 0: 10 models", avg_var(0, 10),0.1)
# out-of-bag, with many bags
rng = random.Random(1)
bags = [[rng.randrange(8) for _ in range(8)] for _ in range(50)]
models = [stump([SIZE[i] for i in b], [PRICE[i] for i in b]) for b in bags]
oob = []
for i in range(8):
    preds = [predict(m, SIZE[i]) for m, b in zip(models, bags) if i not in b]
    oob.append(sum(preds) / len(preds))
check("out-of-bag predictions", [r(p, 2) for p in oob],[5.93, 5.64, 6.02, 8.1, 7.9, 14.62, 15.29, 15.01])
check("out-of-bag mse", r(sum((p - y) ** 2 for p, y in zip(oob, PRICE)) / 8),7.151)
from sklearn.ensemble import BaggingRegressor
from sklearn.tree import DecisionTreeRegressor
bag = BaggingRegressor(DecisionTreeRegressor(max_depth=1), n_estimators=50, oob_score=True, random_state=0).fit([[x] for x in SIZE], PRICE)
check("scikit-learn out-of-bag r squared, and ours", [r(bag.oob_score_, 2), r(1 - sum((p - y) ** 2 for p, y in zip(oob, PRICE)) / sse(PRICE), 2)],[0.65, 0.67])
check("check yourself", [r((1 - 1 / 2) ** 2, 2), avg_var(1, 100)],[0.25, 1])

finish()
