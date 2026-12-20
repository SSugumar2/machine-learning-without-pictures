# Checks every number in 08-trees-and-ensembles/06-random-forest.md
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
import random

check("columns tried at each split: 9, 16, 100 columns", [round(math.sqrt(p)) for p in (9, 16, 100)],[3, 4, 10])
check("regression rule of thumb, a third: 9, 30 columns", [p // 3 for p in (9, 30)],[3, 10])


def gini_mass(rows):
    return len(rows) * gini(labels(rows))


strong = [d for d in DAYS if d[1] == "strong"]
weak = [d for d in DAYS if d[1] == "weak"]
check("gini times rows: all, strong, weak", [r(gini_mass(DAYS)), r(gini_mass(strong)), r(gini_mass(weak))],[4.8, 1.5, 1.667])
root = gini_mass(DAYS) - gini_mass(strong) - gini_mass(weak)
in_strong = gini_mass(strong) - sum(gini_mass(g) for g in groups(strong, 0).values())
in_weak = gini_mass(weak) - sum(gini_mass(g) for g in groups(weak, 0).values())
check("decrease at the root (wind), in strong (weather), in weak (weather)", [r(root), r(in_strong), r(in_weak)],[1.633, 1.5, 0.333])
total = root + in_strong + in_weak
check("importance of weather and wind", [r((in_strong + in_weak) / total), r(root / total)],[0.529, 0.471])


def cart(d):
    return "no" if d[2] <= 19.5 or d[2] > 29 else "yes"


def accuracy(rows):
    return sum(cart(d) == d[3] for d in rows) / len(rows)


def shuffled(col, seed):
    rng = random.Random(seed)
    values = [d[col] for d in DAYS]
    rng.shuffle(values)
    return [tuple(v if i == col else d[i] for i in range(4)) for d, v in zip(DAYS, values)]


check("accuracy of the temperature tree", accuracy(DAYS),1)
check("permutation importance, temperature and wind, 20 shuffles", [r(1 - sum(accuracy(shuffled(2, s)) for s in range(20)) / 20, 2), r(1 - sum(accuracy(shuffled(1, s)) for s in range(20)) / 20, 2)],[0.51, 0])
rng = random.Random(5)
draws = [r(rng.uniform(18, 32), 1) for _ in range(3)]
check("extra trees: three random cuts for temperature", draws,[26.7, 28.4, 29.1])
check("gain of each random cut", [r(gain(DAYS, 2, cut=c)) for c in draws],[0.091, 0.322, 0.322])
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
X = [[d[0] == "sunny", d[0] == "cloudy", d[0] == "rainy", d[1] == "strong", d[2]] for d in DAYS]
f = RandomForestClassifier(n_estimators=200, random_state=0, oob_score=True).fit(X, labels(DAYS))
imp = f.feature_importances_
check("forest importance: weather (3 columns together), wind, temperature", [r(sum(imp[:3]), 2), r(imp[3], 2), r(imp[4], 2)],[0.19, 0.25, 0.56])
check("forest out-of-bag accuracy", r(f.oob_score_, 2),0.9)
e = ExtraTreesClassifier(n_estimators=200, random_state=0).fit(X, labels(DAYS))
check("extra trees importance: weather, wind, temperature", [r(sum(e.feature_importances_[:3]), 2), r(e.feature_importances_[3], 2), r(e.feature_importances_[4], 2)],[0.24, 0.32, 0.44])
check("check yourself", [round(math.sqrt(64)), r(0.6 / (0.6 + 0.2 + 0.2), 2)],[8, 0.6])

finish()
