# Checks every number in 08-trees-and-ensembles/12-stacking-and-blending.md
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


def line(xs, ys):
    n = len(xs)
    sx, sy = sum(xs), sum(ys)
    sxx, sxy = sum(x * x for x in xs), sum(x * y for x, y in zip(xs, ys))
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    return (sy - b * sx) / n, b


def step(xs, ys):
    cut, _ = best_cut(xs, ys)
    return cut, mean([y for x, y in zip(xs, ys) if x <= cut]), mean([y for x, y in zip(xs, ys) if x > cut])


def p_line(m, x):
    return m[0] + m[1] * x


def p_step(m, x):
    return m[1] if x <= m[0] else m[2]


FOLDS = [[0, 1], [2, 3], [4, 5], [6, 7]]
oof_line, oof_step = [0.0] * 8, [0.0] * 8
for test in FOLDS:
    train = [i for i in range(8) if i not in test]
    ml = line([SIZE[i] for i in train], [PRICE[i] for i in train])
    ms = step([SIZE[i] for i in train], [PRICE[i] for i in train])
    for i in test:
        oof_line[i] = p_line(ml, SIZE[i])
        oof_step[i] = p_step(ms, SIZE[i])
check("out-of-fold predictions, line", [r(v, 2) for v in oof_line],[2.74, 4.8, 8.87, 10.48, 9.98, 11.56, 17.4, 19.8])
check("out-of-fold predictions, step", [r(v, 2) for v in oof_step],[6, 6, 5.5, 15, 5.75, 14.5, 15.5, 15.5])
mse = lambda p: sum((a - b) ** 2 for a, b in zip(p, PRICE)) / 8
check("out-of-fold mse: line, step", [r(mse(oof_line)), r(mse(oof_step))],[14.137, 19.445])
# meta-model: price = w1 * line + w2 * step, no intercept
w = solve([[sum(a * a for a in oof_line), sum(a * b for a, b in zip(oof_line, oof_step))],
           [sum(a * b for a, b in zip(oof_line, oof_step)), sum(b * b for b in oof_step)]],
          [sum(a * y for a, y in zip(oof_line, PRICE)), sum(b * y for b, y in zip(oof_step, PRICE))])
check("meta weights for line and step", [r(v) for v in w],[0.731, 0.187])
check("stacked out-of-fold mse", r(mse([w[0] * a + w[1] * b for a, b in zip(oof_line, oof_step)])),12.41)
full_line, full_step = line(SIZE, PRICE), step(SIZE, PRICE)
check("final base models on all rows: line, step", [[r(v) for v in full_line], list(full_step)],[2.286, 1.798, 4.5, 5.75, 15])
check("stacked prediction at 4.5 and 9", [r(w[0] * p_line(full_line, x) + w[1] * p_step(full_step, x), 2) for x in (4.5, 9)],[8.66, 16.3])
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor
st = StackingRegressor([("line", LinearRegression()), ("step", DecisionTreeRegressor(max_depth=1))],
                       final_estimator=LinearRegression(fit_intercept=False), cv=KFold(4)).fit([[x] for x in SIZE], PRICE)
check("same as scikit-learn", [r(v) for v in st.final_estimator_.coef_],[0.731, 0.187])
# blending: base models on even rows, meta-model on odd rows
even, odd = [0, 2, 4, 6], [1, 3, 5, 7]
bl = line([SIZE[i] for i in even], [PRICE[i] for i in even])
bs = step([SIZE[i] for i in even], [PRICE[i] for i in even])
pl = [p_line(bl, SIZE[i]) for i in odd]
ps = [p_step(bs, SIZE[i]) for i in odd]
yo = [PRICE[i] for i in odd]
wb = solve([[sum(a * a for a in pl), sum(a * b for a, b in zip(pl, ps))], [sum(a * b for a, b in zip(pl, ps)), sum(b * b for b in ps)]],
           [sum(a * y for a, y in zip(pl, yo)), sum(b * y for b, y in zip(ps, yo))])
check("blend: hold-out predictions line, step", [[r(v, 2) for v in pl], [r(v, 2) for v in ps]],[6.05, 9.75, 13.45, 17.15, 5, 5, 14.5, 14.5])
check("blend weights", [r(v) for v in wb],[0.208, 0.862])
check("check yourself", [0.3 * 10 + 0.7 * 20],17)

finish()
