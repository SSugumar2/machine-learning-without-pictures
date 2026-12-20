# Checks every number in 08-trees-and-ensembles/04-pruning.md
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

TEST_X = [1.5, 2.5, 3.5, 5.5, 6.5, 7.5]
TEST_Y = [5.5, 5.5, 5.5, 15, 15, 15]
from sklearn.tree import DecisionTreeRegressor
X = [[x] for x in SIZE]


def test_mse(model):
    return sum((p - y) ** 2 for p, y in zip(model.predict([[x] for x in TEST_X]), TEST_Y)) / len(TEST_Y)


def train_mse(model):
    return sum((p - y) ** 2 for p, y in zip(model.predict(X), PRICE)) / 8


full = DecisionTreeRegressor(random_state=0).fit(X, PRICE)
d1 = DecisionTreeRegressor(max_depth=1).fit(X, PRICE)
d2 = DecisionTreeRegressor(max_depth=2).fit(X, PRICE)
m3 = DecisionTreeRegressor(min_samples_leaf=3).fit(X, PRICE)
check("leaves: full, depth 1, depth 2, min leaf 3", [full.get_n_leaves(), d1.get_n_leaves(), d2.get_n_leaves(), m3.get_n_leaves()],[8, 2, 4, 2])
check("training mse", [r(train_mse(m)) for m in (full, d1, d2, m3)],[0, 0.594, 0.208, 0.594])
check("test mse", [r(test_mse(m)) for m in (full, d1, d2, m3)],[0.458, 0.031, 0.139, 0.031])
check("min leaf 3 cuts", [r(v, 1) for v in sorted(m3.tree_.threshold) if v > 0],4.5)
path = full.cost_complexity_pruning_path(X, PRICE)
check("alphas where a branch is cut off", [r(a) for a in path.ccp_alphas],[0, 0.042, 0.062, 0.062, 0.125, 0.26, 21.391])
check("total leaf impurity after each cut", [r(v) for v in path.impurities],[0, 0.083, 0.146, 0.208, 0.333, 0.594, 21.984])
# by hand: (error of the node as one leaf - error of its leaves) / n / (leaves - 1)
check("alpha of node 5, 6, 5 with its 3 leaves", r(sse([5, 6, 5]) / 8 / (3 - 1)),0.042)
check("alpha of node 15, 16 and of node 14, 15", [r(sse([15, 16]) / 8), r(sse([14, 15]) / 8)],[0.062, 0.062])
check("alpha of the right side, leaves 15 16 and 14 15", r((sse([15, 16, 14, 15]) - sse([15, 16]) - sse([14, 15])) / 8 / (2 - 1)),0.125)
check("alpha of the left side, leaves 5 6 5 and 7", r((sse([5, 6, 5, 7]) - sse([5, 6, 5])) / 8 / (2 - 1)),0.26)
check("sse of left side, of 5 6 5, of right side", [sse([5, 6, 5, 7]), r(sse([5, 6, 5])), sse([15, 16, 14, 15])],[2.75, 0.667, 2])
check("alpha of the root at the end", r((sse(PRICE) - sse([5, 6, 5, 7]) - sse([15, 16, 14, 15])) / 8 / (2 - 1)),21.391)
check("cost with alpha 0.3 for 8, 2 and 1 leaves", [r(0 + 0.3 * 8), r((sse([5, 6, 5, 7]) + sse([15, 16, 14, 15])) / 8 + 0.3 * 2), r(sse(PRICE) / 8 + 0.3 * 1)],[2.4, 1.194, 22.284])
pruned = DecisionTreeRegressor(random_state=0, ccp_alpha=0.3).fit(X, PRICE)
check("pruned with alpha 0.3: leaves, test mse", [pruned.get_n_leaves(), r(test_mse(pruned))],[2, 0.031])
check("check yourself", [r((10 - 4) / (4 - 1))],2)

finish()
