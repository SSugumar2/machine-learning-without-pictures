# Checks every number in 09-clustering-reduction-and-patterns/02-k-means.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


POINTS = [(1, 1), (2, 1), (1, 2), (6, 5), (7, 5), (6, 6), (4, 3)]


def nearest(p, centres):
    return min(range(len(centres)), key=lambda k: math.dist(p, centres[k]))


def cost(centres):
    return sum(math.dist(p, centres[nearest(p, centres)]) ** 2 for p in POINTS)


def step(centres):
    groups = [[p for p in POINTS if nearest(p, centres) == k] for k in range(len(centres))]
    return [tuple(sum(p[i] for p in g) / len(g) for i in range(2)) for g in groups], groups


c = [(1, 1), (2, 1)]
history = [(c, cost(c))]
for _ in range(4):
    c, g = step(c)
    history.append((c, cost(c)))
check("costs: start, then after each round", [r(h[1]) for h in history],[123, 15.75, 10.833, 10.833, 10.833])
check("centres after round 1", [[r(v) for v in p] for p in history[1][0]],[1, 1.5, 5, 4])
check("centres after round 2", [[r(v) for v in p] for p in history[2][0]],[1.333, 1.333, 5.75, 4.75])
check("centres after round 3", [[r(v) for v in p] for p in history[3][0]],[1.333, 1.333, 5.75, 4.75])
check("who is in which group at the end", [nearest(p, history[-1][0]) for p in POINTS],[0, 0, 0, 1, 1, 1, 1])
# k = 3 from a start with all three centres in the near group: it gets stuck


def run(centres, rounds=10):
    for _ in range(rounds):
        groups = [[p for p in POINTS if nearest(p, centres) == k] for k in range(len(centres))]
        centres = [tuple(sum(p[i] for p in g) / len(g) for i in range(2)) for g in groups]
    return centres


stuck = run([(1, 1), (2, 1), (1, 2)])
good = run([(1, 1), (6, 5), (7, 5)])
check("k 3, bad start: centres and cost", [[[r(v) for v in p] for p in stuck], r(cost(stuck))],[1.5, 1, 5.75, 4.75, 1, 2, 10])
check("k 3, good start: centres and cost", [[[r(v) for v in p] for p in good], r(cost(good))],[1.333, 1.333, 4, 3, 6.333, 5.333, 2.667])

# k-means++: choose the second centre with chance proportional to squared distance
first = (1, 1)
d2 = [math.dist(p, first) ** 2 for p in POINTS]
check("squared distances to the first centre", d2,[0, 1, 1, 41, 52.0, 50.0, 13.0])
check("chances for the second centre", [r(v / sum(d2)) for v in d2],[0, 0.006, 0.006, 0.259, 0.329, 0.316, 0.082])
check("chance the second centre is in the far group", r(sum(d2[3:6]) / sum(d2)),0.905)
# mini-batch update
centre, seen = [5.0, 5.0], 0
for p in [(6, 5), (7, 5), (6, 6)]:
    seen += 1
    rate = 1 / seen
    centre = [c_ + rate * (x - c_) for c_, x in zip(centre, p)]
check("mini-batch centre after three points (start counts 0)", [r(v) for v in centre],[6.333, 5.333])
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
inert = [r(KMeans(k, n_init=10, random_state=0).fit(POINTS).inertia_) for k in (1, 2, 3, 4)]
check("inertia for k 1 to 4", inert,[64.286, 10.083, 2.667, 1.833])
check("silhouette for k 2, 3, 4", [r(silhouette_score(POINTS, KMeans(k, n_init=10, random_state=0).fit_predict(POINTS))) for k in (2, 3, 4)],[0.656, 0.556, 0.324])
check("same as scikit-learn from the same start", [[r(v) for v in p] for p in KMeans(2, init=[[1, 1], [2, 1]], n_init=1).fit(POINTS).cluster_centers_],[1.333, 1.333, 5.75, 4.75])
check("check yourself", [r((2 + 4 + 9) / 3), r(4 / (1 + 4 + 0 + 4))],[5, 0.444])

finish()
