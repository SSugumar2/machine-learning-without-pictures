# Checks every number in 10-recommendation-and-networks/02-collaborative-filtering.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


# ratings 1 to 5; None means not rated
R = {
    "Asha": {"A": 5, "B": 4, "C": 1, "D": None},
    "Ben": {"A": 4, "B": 5, "C": 2, "D": 1},
    "Chitra": {"A": 1, "B": 2, "C": 5, "D": 4},
    "Dev": {"A": 2, "B": None, "C": 4, "D": 5},
    "Esha": {"A": 5, "B": 5, "C": None, "D": 2},
}
USERS = list(R)
ITEMS = ["A", "B", "C", "D"]


def mean(u):
    vals = [v for v in R[u].values() if v is not None]
    return sum(vals) / len(vals)


def sim_users(u, v):
    both = [i for i in ITEMS if R[u][i] is not None and R[v][i] is not None]
    a = [R[u][i] - mean(u) for i in both]
    b = [R[v][i] - mean(v) for i in both]
    top = sum(x * y for x, y in zip(a, b))
    return top / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def predict_user(u, item, k=2):
    others = [v for v in USERS if v != u and R[v][item] is not None]
    best = sorted(others, key=lambda v: -sim_users(u, v))[:k]
    top = sum(sim_users(u, v) * (R[v][item] - mean(v)) for v in best)
    return mean(u) + top / sum(abs(sim_users(u, v)) for v in best), best


check("user means", [r(mean(u)) for u in USERS],[3.333, 3, 3, 3.667, 4])
check("similarity of asha to ben, chitra, dev, esha", [r(sim_users("Asha", v)) for v in USERS[1:]],[0.74, -0.981, -0.73, 0.919])
p, best = predict_user("Asha", "D")
check("asha's two most similar who rated D", best,['Esha', 'Ben'])
check("predicted rating of asha for D", r(p, 2),1.33)


def item_vec(i):
    out = []
    for u in USERS:
        out.append(R[u][i] - mean(u) if R[u][i] is not None else None)
    return out


def sim_items(i, j):
    pairs = [(a, b) for a, b in zip(item_vec(i), item_vec(j)) if a is not None and b is not None]
    top = sum(a * b for a, b in pairs)
    return top / math.sqrt(sum(a * a for a, b in pairs) * sum(b * b for a, b in pairs))


check("item similarity of B to A, C, D (adjusted cosine)", [r(sim_items("B", j)) for j in ("A", "C", "D")],[0.813, -0.737, -0.953])


def predict_item(u, item, k=2):
    rated = [j for j in ITEMS if j != item and R[u][j] is not None]
    best = sorted(rated, key=lambda j: -sim_items(item, j))[:k]
    pos = [j for j in best if sim_items(item, j) > 0]
    return sum(sim_items(item, j) * R[u][j] for j in pos) / sum(sim_items(item, j) for j in pos), pos


p2, used = predict_item("Dev", "B")
check("dev and film B: films used", used,'A')
check("dev's predicted rating for B", r(p2, 2),2)
check("filled share of the table", r(sum(v is not None for u in USERS for v in R[u].values()) / 20, 2),0.85)
check("check yourself", [r(3 + (0.8 * 1 + 0.2 * -1) / (0.8 + 0.2), 2)],3.6)

finish()
