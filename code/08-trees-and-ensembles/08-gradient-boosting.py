# Checks every number in 08-trees-and-ensembles/08-gradient-boosting.md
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


def fit_stump(xs, residuals):
    cut, _ = best_cut(xs, residuals)
    left = [g for x, g in zip(xs, residuals) if x <= cut]
    right = [g for x, g in zip(xs, residuals) if x > cut]
    return cut, mean(left), mean(right)


def boost(rounds, rate):
    pred = [mean(PRICE)] * 8
    steps = []
    for _ in range(rounds):
        res = [y - p for y, p in zip(PRICE, pred)]
        cut, a, b = fit_stump(SIZE, res)
        pred = [p + rate * (a if x <= cut else b) for p, x in zip(pred, SIZE)]
        steps.append((res, (cut, a, b), pred))
    return steps


steps = boost(3, 0.5)
check("start: the mean", mean(PRICE),10.375)
check("round 1 residuals", steps[0][0],[-5.375, -4.375, -5.375, -3.375, 4.625, 5.625, 3.625, 4.625])
check("round 1 stump", [steps[0][1][0], steps[0][1][1], steps[0][1][2]],[4.5, -4.625, 4.625])
check("round 1 predictions", [r(p, 4) for p in steps[0][2]],[8.0625, 8.0625, 8.0625, 8.0625, 12.6875, 12.6875, 12.6875, 12.6875])
check("round 2 residuals", [r(v, 4) for v in steps[1][0]],[-3.0625, -2.0625, -3.0625, -1.0625, 2.3125, 3.3125, 1.3125, 2.3125])
check("round 2 stump", [steps[1][1][0], r(steps[1][1][1], 4), r(steps[1][1][2], 4)],[4.5, -2.3125, 2.3125])
check("round 3 stump", [steps[2][1][0], r(steps[2][1][1], 4), r(steps[2][1][2], 4)],[3.5, -1.5729, 0.9437])
check("training mse at start and after each round", [r(sse(PRICE) / 8)] + [r(sum((y - p) ** 2 for y, p in zip(PRICE, s[2])) / 8) for s in steps],[21.984, 5.941, 1.931, 0.817])
check("negative slope of half squared error is the residual", r(-nudge(lambda p: 0.5 * (7 - p) ** 2, 4)),3)
from sklearn.ensemble import GradientBoostingRegressor
g = GradientBoostingRegressor(n_estimators=3, learning_rate=0.5, max_depth=1).fit([[x] for x in SIZE], PRICE)
check("same as scikit-learn", [r(p, 4) for p in g.predict([[x] for x in SIZE])],[6.1198, 6.1198, 6.1198, 7.3781, 14.3156, 14.3156, 14.3156, 14.3156])
# classification: did the customer buy? one column x
CX = [1, 2, 3, 4, 5, 6]
CY = [0, 0, 1, 0, 1, 1]
f0 = math.log(3 / 3)
check("start: log odds of 3 out of 6", f0,0)
p0 = 1 / (1 + math.exp(-f0))
res = [y - p0 for y in CY]
check("residuals y minus p", res,[-0.5, -0.5, 0.5, -0.5, 0.5, 0.5])
cut, _ = best_cut(CX, res)
check("best cut for the residuals", cut,2.5)
left = [g for x, g in zip(CX, res) if x <= cut]
right = [g for x, g in zip(CX, res) if x > cut]
lv = sum(left) / sum(p0 * (1 - p0) for _ in left)
rv = sum(right) / sum(p0 * (1 - p0) for _ in right)
check("leaf values: sum of residuals over sum of p(1-p)", [r(lv), r(rv)],[-2, 1])
check("new chances with rate 1, left and right", [r(1 / (1 + math.exp(-(f0 + lv)))), r(1 / (1 + math.exp(-(f0 + rv))))],[0.119, 0.731])
from sklearn.ensemble import GradientBoostingClassifier
gc = GradientBoostingClassifier(n_estimators=1, learning_rate=1, max_depth=1).fit([[x] for x in CX], CY)
check("same as scikit-learn", [r(v) for v in gc.predict_proba([[1], [6]])[:, 1]],[0.119, 0.731])
check("check yourself", [10 - 7, 7 + 0.1 * 3],[3, 7.3])

finish()
