# Checks every number in 07-neighbours-probability-and-margins/02-k-nearest-neighbours.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


PEOPLE = {
    "Asha": ((1, 1), "A"), "Ben": ((2, 1), "A"), "Chitra": ((1, 2), "A"),
    "Dev": ((5, 5), "B"), "Esha": ((6, 5), "B"), "Farid": ((5, 6), "B"), "Gopal": ((3, 3), "B"),
}
MARKS = {"Asha": 50, "Ben": 55, "Chitra": 52, "Dev": 80, "Esha": 85, "Farid": 82, "Gopal": 60}
NEHA = (3, 2)


def nearest(point, k, people=PEOPLE):
    ranked = sorted(people, key=lambda n: math.dist(point, people[n][0]))
    return [(n, math.dist(point, people[n][0])) for n in ranked[:k]]


def vote(point, k, weighted=False, people=PEOPLE):
    votes = {}
    for n, d in nearest(point, k, people):
        votes[people[n][1]] = votes.get(people[n][1], 0) + (1 / d if weighted else 1)
    return max(votes, key=votes.get), votes


def leave_one_out(k):
    wrong = 0
    for n in PEOPLE:
        rest = {m: v for m, v in PEOPLE.items() if m != n}
        wrong += vote(PEOPLE[n][0], k, people=rest)[0] != PEOPLE[n][1]
    return wrong


check("distances from neha", [r(d) for n, d in nearest(NEHA, 7)],[1, 1.414, 2, 2.236, 3.606, 4.243, 4.472])
check("order of neighbours", [n for n, d in nearest(NEHA, 7)],['Gopal', 'Ben', 'Chitra', 'Asha', 'Dev', 'Esha', 'Farid'])
check("k 1, 3, 5", [vote(NEHA, 1)[0], vote(NEHA, 3)[0], vote(NEHA, 5)[0]],['B', 'A', 'A'])
lab, v = vote(NEHA, 3, weighted=True)
check("weighted k 3", [lab, r(v["A"]), r(v["B"])],['A', 1.207, 1])
check("leave one out mistakes for k 1, 3, 5, 7", [leave_one_out(k) for k in (1, 3, 5, 7)],[1, 1, 4, 4])
near = nearest(NEHA, 3)
check("regression k 3", r(sum(MARKS[n] for n, d in near) / 3, 2),55.67)
check("weighted regression k 3", r(sum(MARKS[n] / d for n, d in near) / sum(1 / d for n, d in near), 2),56.59)
import random
rng = random.Random(0)


def spread(dim, n=200):
    pts = [[rng.random() for _ in range(dim)] for _ in range(n)]
    q = [rng.random() for _ in range(dim)]
    ds = [math.dist(q, p) for p in pts]
    return min(ds) / max(ds)


check("nearest over farthest, dims 2, 10, 100, 1000", [r(spread(d), 2) for d in (2, 10, 100, 1000)],[0.03, 0.37, 0.74, 0.92])
check("edge to hold 10 percent, dims 1, 2, 10, 100", [r(0.1 ** (1 / d), 3) for d in (1, 2, 10, 100)],[0.1, 0.316, 0.794, 0.977])
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
X = [p for p, l in PEOPLE.values()]
y = [l for p, l in PEOPLE.values()]
check("same as scikit-learn", [KNeighborsClassifier(1).fit(X, y).predict([NEHA])[0], KNeighborsClassifier(3).fit(X, y).predict([NEHA])[0],
      r(KNeighborsRegressor(3).fit(X, list(MARKS.values())).predict([NEHA])[0], 2)], ['B', 'A', 55.67])
check("check yourself", [r(0.1 ** (1 / 2), 2), r(0.01 ** (1 / 2), 2)],[0.32, 0.1])

finish()
