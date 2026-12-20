# Checks every number in 08-trees-and-ensembles/02-decision-tree-for-classification.md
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

def best_split(rows, cols, measure, use_ratio=False):
    """Returns (score, column, cut) of the best split, or None."""
    options = []
    for c in cols:
        if c == 2:
            vals = sorted(set(d[2] for d in rows))
            for a, b in zip(vals, vals[1:]):
                cut = (a + b) / 2
                g = gain(rows, 2, measure, cut)
                options.append((g / split_info(rows, 2, cut) if use_ratio else g, 2, cut))
        elif len(set(d[c] for d in rows)) > 1:
            g = gain(rows, c, measure)
            options.append((g / split_info(rows, c) if use_ratio else g, c, None))
    options = [o for o in options if o[0] > 1e-12]
    return max(options, key=lambda o: o[0]) if options else None


def build(rows, cols, measure=entropy, use_ratio=False, binary=False, out=None, depth=0):
    """Writes one line per node: depth, the question or the answer, and the counts."""
    out = [] if out is None else out
    ys = labels(rows)
    counts = f"{ys.count('yes')} yes {ys.count('no')} no"
    if binary:
        b = best_binary(rows)
    else:
        b = best_split(rows, cols, measure, use_ratio)
    if len(set(ys)) == 1 or b is None:
        out.append((depth, "answer " + max(set(ys), key=ys.count), counts))
        return out
    score, c, cut = b
    name = [k for k, v in COLS.items() if v == c][0]
    if binary and cut is not None and c != 2:
        out.append((depth, f"is {name} {cut}?", counts))
        build([d for d in rows if d[c] == cut], cols, binary=True, out=out, depth=depth + 1)
        build([d for d in rows if d[c] != cut], cols, binary=True, out=out, depth=depth + 1)
        return out
    if cut is not None:
        out.append((depth, f"is {name} at most {cut}?", counts))
    else:
        out.append((depth, f"which {name}?", counts))
    for key, g in sorted(groups(rows, c, cut).items(), key=lambda kv: (kv[0] != "low", kv[0])):
        build(g, cols, measure, use_ratio, binary, out, depth + 1)
    return out


def best_binary(rows):
    """CART: every question has two answers. Categories are tested one value against the rest."""
    best = None
    n = len(rows)
    for c in (0, 1, 2):
        if c == 2:
            vals = sorted(set(d[2] for d in rows))
            tests = [((a + b) / 2, [d for d in rows if d[2] <= (a + b) / 2], [d for d in rows if d[2] > (a + b) / 2]) for a, b in zip(vals, vals[1:])]
        else:
            tests = [(v, [d for d in rows if d[c] == v], [d for d in rows if d[c] != v]) for v in sorted(set(d[c] for d in rows))]
        for cut, left, right in tests:
            if left and right:
                g = gini(labels(rows)) - len(left) / n * gini(labels(left)) - len(right) / n * gini(labels(right))
                if g > 1e-12 and (best is None or g > best[0] + 1e-12):
                    best = (g, c, cut)
    return best


id3 = build(DAYS, [0, 1])
check("id3 tree, depth and node", [f"{d} {q} ({c})" for d, q, c in id3],['0 which wind? (6 yes 4 no)', '1 which weather? (1 yes 3 no)', '2 answer yes (1 yes 0 no)', '2 answer no (0 yes 2 no)', '2 answer no (0 yes 1 no)', '1 which weather? (5 yes 1 no)', '2 answer yes (1 yes 0 no)', '2 answer yes (2 yes 0 no)', '2 answer yes (2 yes 1 no)'])
check("id3 leaves", sum(q.startswith("answer") for d, q, c in id3),6)
strong = [d for d in DAYS if d[1] == "strong"]
weak = [d for d in DAYS if d[1] == "weak"]
check("gain of weather inside strong and inside weak", [r(gain(strong, 0)), r(gain(weak, 0))],[0.811, 0.191])
sunny_weak = [d for d in weak if d[0] == "sunny"]
check("sunny and weak days", [(d[2], d[3]) for d in sunny_weak],[30, 'no', 24, 'yes', 22, 'yes'])
c45 = build(DAYS, [0, 1, 2], use_ratio=True)
check("c4.5 tree", [f"{d} {q} ({c})" for d, q, c in c45],['0 is temperature at most 19.5? (6 yes 4 no)', '1 answer no (0 yes 2 no)', '1 is temperature at most 29.0? (6 yes 2 no)', '2 answer yes (6 yes 0 no)', '2 answer no (0 yes 2 no)'])
cart = build(DAYS, [0, 1, 2], binary=True)
check("cart tree", [f"{d} {q} ({c})" for d, q, c in cart],['0 is temperature at most 19.5? (6 yes 4 no)', '1 answer no (0 yes 2 no)', '1 is temperature at most 29.0? (6 yes 2 no)', '2 answer yes (6 yes 0 no)', '2 answer no (0 yes 2 no)'])
right = [d for d in DAYS if d[2] > 19.5]
check("cart second question: gini decrease of temperature 29 and wind", [r(gini(labels(right)) - 6 / 8 * 0 - 2 / 8 * 0), r(gain(right, 1, gini))],[0.375, 0.042])


def predict_id3(d):
    if d[1] == "strong":
        return {"cloudy": "yes", "rainy": "no", "sunny": "no"}[d[0]]
    return "yes"


def predict_cart(d):
    return "no" if d[2] <= 19.5 or d[2] > 29 else "yes"


NEW = [("sunny", "strong", 25), ("rainy", "weak", 17), ("cloudy", "weak", 33)]
check("new days: id3", [predict_id3(d) for d in NEW],['no', 'yes', 'yes'])
check("new days: cart", [predict_cart(d) for d in NEW],['yes', 'no', 'no'])
from sklearn.tree import DecisionTreeClassifier
t = DecisionTreeClassifier(random_state=0).fit([[d[2]] for d in DAYS], labels(DAYS))
check("scikit-learn on temperature: cuts and leaves", [[r(v, 1) for v in t.tree_.threshold if v > 0], t.get_n_leaves()],[19.5, 29, 3])
check("check yourself", [r(gain([("a", "x", 0, "yes"), ("a", "x", 0, "yes"), ("b", "x", 0, "no"), ("b", "x", 0, "no")], 0))],1)

finish()
