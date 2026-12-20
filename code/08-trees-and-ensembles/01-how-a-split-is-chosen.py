# Checks every number in 08-trees-and-ensembles/01-how-a-split-is-chosen.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


# day: weather, wind, temperature, played
DAYS = [
    ("sunny", "weak", 30, "no"), ("sunny", "strong", 32, "no"), ("sunny", "weak", 24, "yes"),
    ("cloudy", "weak", 28, "yes"), ("cloudy", "strong", 22, "yes"), ("rainy", "weak", 20, "yes"),
    ("rainy", "strong", 18, "no"), ("rainy", "weak", 21, "yes"), ("sunny", "weak", 22, "yes"),
    ("rainy", "strong", 19, "no"),
]
COLS = {"weather": 0, "wind": 1, "temperature": 2}


def labels(rows):
    return [d[3] for d in rows]


def entropy(ys):
    n = len(ys)
    return -sum(ys.count(c) / n * math.log2(ys.count(c) / n) for c in set(ys))


def gini(ys):
    n = len(ys)
    return 1 - sum((ys.count(c) / n) ** 2 for c in set(ys))


def groups(rows, col, cut=None):
    out = {}
    for d in rows:
        key = d[col] if cut is None else ("low" if d[col] <= cut else "high")
        out.setdefault(key, []).append(d)
    return out


def gain(rows, col, measure=entropy, cut=None):
    n = len(rows)
    after = sum(len(g) / n * measure(labels(g)) for g in groups(rows, col, cut).values())
    return measure(labels(rows)) - after


def split_info(rows, col, cut=None):
    n = len(rows)
    return -sum(len(g) / n * math.log2(len(g) / n) for g in groups(rows, col, cut).values())


check("counts yes and no", [labels(DAYS).count("yes"), labels(DAYS).count("no")],[6, 4])
check("entropy and gini at the start", [r(entropy(labels(DAYS))), r(gini(labels(DAYS)))],[0.971, 0.48])
GW, GN = groups(DAYS, 0), groups(DAYS, 1)
check("weather: groups yes/no", [[k, labels(v).count("yes"), labels(v).count("no")] for k, v in sorted(GW.items())],['cloudy', 2, 0, 'rainy', 2, 2, 'sunny', 2, 2])
check("weather: entropy of each group", [r(entropy(labels(v))) for k, v in sorted(GW.items())],[0, 1, 1])
check("wind: groups yes/no", [[k, labels(v).count("yes"), labels(v).count("no")] for k, v in sorted(GN.items())],['strong', 1, 3, 'weak', 5, 1])
check("wind: entropy of each group", [r(entropy(labels(v))) for k, v in sorted(GN.items())],[0.811, 0.65])
check("information gain weather, wind", [r(gain(DAYS, 0)), r(gain(DAYS, 1))],[0.171, 0.256])
temps = sorted(set(d[2] for d in DAYS))
cuts = [(a + b) / 2 for a, b in zip(temps, temps[1:])]
check("possible cuts", cuts,[18.5, 19.5, 20.5, 21.5, 23, 26, 29, 31])
check("gain of each cut", [r(gain(DAYS, 2, cut=c)) for c in cuts],[0.144, 0.322, 0.091, 0.02, 0.02, 0.091, 0.322, 0.144])
best = max(cuts, key=lambda c: gain(DAYS, 2, cut=c))
check("best cut and its gain", [best, r(gain(DAYS, 2, cut=best))],[19.5, 0.322])
check("split information weather, wind, temperature at best", [r(split_info(DAYS, 0)), r(split_info(DAYS, 1)), r(split_info(DAYS, 2, best))],[1.522, 0.971, 0.722])
check("gain ratio weather, wind, temperature", [r(gain(DAYS, 0) / split_info(DAYS, 0)), r(gain(DAYS, 1) / split_info(DAYS, 1)), r(gain(DAYS, 2, cut=best) / split_info(DAYS, 2, best))],[0.112, 0.264, 0.446])
check("day number as a column: gain and ratio", [r(entropy(labels(DAYS))), r(entropy(labels(DAYS)) / math.log2(10))],[0.971, 0.292])
check("gini decrease weather, wind, best temperature", [r(gain(DAYS, 0, gini)), r(gain(DAYS, 1, gini)), r(gain(DAYS, 2, gini, best))],[0.08, 0.163, 0.18])
gcuts = max(cuts, key=lambda c: gain(DAYS, 2, gini, c))
check("best cut by gini", gcuts,19.5)
check("entropy and gini of 50-50, 90-10, pure", [entropy(["a", "b"]), r(entropy(["a"] * 9 + ["b"])), r(gini(["a", "b"])), r(gini(["a"] * 9 + ["b"])), gini(["a"])],[1, 0.469, 0.5, 0.18, 0])
HOURS = [0, 0, 3, 4, 4, 5, 0, 4, 3, 0]


def var(v):
    m = sum(v) / len(v)
    return sum((x - m) ** 2 for x in v) / len(v)


def var_drop(col, cut=None):
    rows = [d + (h,) for d, h in zip(DAYS, HOURS)]
    after = sum(len(g) / 10 * var([d[4] for d in g]) for g in groups(rows, col, cut).values())
    return var(HOURS) - after


check("variance of hours", r(var(HOURS), 3),3.81)
vcut = max(cuts, key=lambda c: var_drop(2, c))
check("best temperature cut for hours", vcut,19.5)
check("variance drop weather, wind, temperature at best cut", [r(var_drop(0)), r(var_drop(1)), r(var_drop(2, vcut))],[0.835, 1.127, 1.322])
check("hours: mean of each weather group", [sum(h for d, h in zip(DAYS, HOURS) if d[0] == w) / [d[0] for d in DAYS].count(w) for w in ("cloudy", "rainy", "sunny")],[4, 2.25, 1.5])
from sklearn.tree import DecisionTreeClassifier
X = [[d[2]] for d in DAYS]
t = DecisionTreeClassifier(criterion="entropy", max_depth=1).fit(X, labels(DAYS))
check("scikit-learn picks the same cut", t.tree_.threshold[0],19.5)
check("check yourself", [r(entropy(["a"] * 3 + ["b"])), r(gini(["a"] * 3 + ["b"]))],[0.811, 0.375])

finish()
