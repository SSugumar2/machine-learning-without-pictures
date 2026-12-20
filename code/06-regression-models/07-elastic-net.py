# Checks every number in 06-regression-models/07-elastic-net.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


def soft_threshold(value, amount):
    if value > amount:
        return value - amount
    if value < -amount:
        return value + amount
    return 0.0


def elastic_net(X, y, strength, share, rounds=2000):
    """share 1 is lasso, share 0 is ridge. X and y are centred."""
    n, k = len(X), len(X[0])
    w = [0.0] * k
    for _ in range(rounds):
        for j in range(k):
            left = [v - sum(w[i] * row[i] for i in range(k) if i != j) for row, v in zip(X, y)]
            pull = sum(row[j] * e for row, e in zip(X, left)) / n
            size = sum(row[j] ** 2 for row in X) / n
            w[j] = soft_threshold(pull, strength * share) / (size + strength * (1 - share))
    return w


x, y = [[-1.5], [-0.5], [0.5], [1.5]], [-27.5, 2.5, 2.5, 22.5]
check("one weight, strength 5", [r(elastic_net(x, y, 5, s)[0]) for s in (0, 0.25, 0.5, 0.75, 1)],[3, 3.5, 4.333, 6, 11])
check("by hand, share 0.5", [18.75 - 2.5, 1.25 + 2.5, r(16.25 / 3.75)],[16.25, 3.75, 4.333])
twins = [[v[0], v[0], z] for v, z in zip(x, (1, -1, -1, 1))]
check("twins and a useless input, strength 5", [[r(v, 2) for v in elastic_net(twins, y, 5, s)] for s in (1, 0.5, 0)],[11, 0, 0, 3.25, 3.25, 0, 2.5, 2.5, -0.42])
check("pull of the third input", sum(row[2] * v for row, v in zip(twins, y)) / 4,-2.5)
check("sum of squares when sharing 8", [8 ** 2 + 0, 4 ** 2 + 4 ** 2, 6 ** 2 + 2 ** 2],[64, 32, 40])
from sklearn.linear_model import ElasticNet
check("same as scikit-learn", [r(v, 2) for v in ElasticNet(alpha=5, l1_ratio=0.5, tol=1e-12, max_iter=100000).fit(twins, y).coef_],[3.25, 3.25, 0])
check("check yourself", [r((10 - 4 * 0.5) / (2 + 4 * 0.5))],2)

finish()
