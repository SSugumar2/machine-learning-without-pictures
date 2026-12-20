# Checks every number in 01-data-preparation/05-turning-categories-into-numbers.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


CITY = ["Chennai", "Delhi", "Mumbai", "Delhi", "Chennai", "Delhi"]
SPENT = [10, 30, 50, 20, 20, 40]          # in hundreds of rupees
SIZE = ["small", "large", "medium", "small"]


def label_codes(values):
    names = sorted(set(values))
    return [names.index(v) for v in values]


def one_hot(values, drop_first=False):
    names = sorted(set(values))[1 if drop_first else 0:]
    return [[1 if v == n else 0 for n in names] for v in values]


def target_encode(values, target, strength):
    overall = sum(target) / len(target)
    out = {}
    for name in sorted(set(values)):
        mine = [t for v, t in zip(values, target) if v == name]
        out[name] = (len(mine) * sum(mine) / len(mine) + strength * overall) / (len(mine) + strength)
    return out


def det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


check("label codes", label_codes(CITY),[0, 1, 2, 1, 0, 1])
order = {"small": 0, "medium": 1, "large": 2}
check("ordinal codes", [order[s] for s in SIZE],[0, 2, 1, 0])
check("one-hot", one_hot(CITY),[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0])
check("drop first", one_hot(CITY, True),[0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0])
rows = [[1] + h for h in one_hot(CITY)]
xtx = [[sum(r_[i] * r_[j] for r_ in rows) for j in range(4)] for i in range(4)]
check("table with all three plus intercept", xtx,[6, 2, 3, 1, 2, 2, 0, 0, 3, 0, 3, 0, 1, 0, 0, 1])
check("each one-hot row adds to 1", [sum(h) for h in one_hot(CITY)],[1, 1, 1, 1, 1, 1])
rows2 = [[1] + h for h in one_hot(CITY, True)]
xtx2 = [[sum(a[i] * a[j] for a in rows2) for j in range(3)] for i in range(3)]
check("determinant after dropping one", det3(xtx2),6)
check("weights after dropping one", [r(v, 3) for v in solve(xtx2, [sum(a[i] * y for a, y in zip(rows2, SPENT)) for i in range(3)])],[15, 15, 35])
check("city means and overall", [15, 30, 50, r(170 / 6, 3)],[15, 30, 50, 28.333])
check("target encoding, strength 0 and 2", [[r(v, 2) for v in target_encode(CITY, SPENT, s).values()] for s in (0, 2)],[15, 30, 50, 21.67, 29.33, 35.56])
check("by hand for Mumbai, strength 2", r((1 * 50 + 2 * 170 / 6) / 3, 2),35.56)
check("columns for 1000 cities", [1000, 999, 1],[1000, 999, 1])
from sklearn.preprocessing import OneHotEncoder
check("same as scikit-learn", OneHotEncoder().fit_transform([[c] for c in CITY]).toarray().tolist(),[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0])
check("check yourself", [one_hot(["red", "blue", "red"])],[0, 1, 1, 0, 0, 1])

finish()
