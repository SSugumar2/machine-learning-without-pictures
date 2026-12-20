# Checks every number in 09-clustering-reduction-and-patterns/01-hierarchical-clustering.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


PEOPLE = {"Asha": (0, 0), "Ben": (0, 1), "Chitra": (4, 0), "Dev": (4, 3), "Esha": (9, 1)}
NAMES = list(PEOPLE)


def d(a, b):
    return math.dist(PEOPLE[a], PEOPLE[b])


def centre(group):
    return tuple(sum(PEOPLE[n][i] for n in group) / len(group) for i in range(2))


def link(g, h, how):
    pairs = [d(a, b) for a in g for b in h]
    if how == "single":
        return min(pairs)
    if how == "complete":
        return max(pairs)
    if how == "average":
        return sum(pairs) / len(pairs)
    if how == "centroid":
        return math.dist(centre(g), centre(h))
    if how == "ward":
        # how much the total squared spread grows when g and h are joined
        return len(g) * len(h) / (len(g) + len(h)) * math.dist(centre(g), centre(h)) ** 2


def agglomerate(how):
    groups = [(n,) for n in NAMES]
    steps = []
    while len(groups) > 1:
        i, j = min(((i, j) for i in range(len(groups)) for j in range(i + 1, len(groups))),
                   key=lambda p: link(groups[p[0]], groups[p[1]], how))
        h = link(groups[i], groups[j], how)
        steps.append((groups[i], groups[j], r(h)))
        joined = groups[i] + groups[j]
        groups = [g for k, g in enumerate(groups) if k not in (i, j)] + [joined]
    return steps


check("all distances", [r(d(a, b)) for i, a in enumerate(NAMES) for b in NAMES[i + 1:]],[1, 4, 5, 9.055, 4.123, 4.472, 9, 3, 5.099, 5.385])
check("single", [f"{'+'.join(a)} with {'+'.join(b)} at {h}" for a, b, h in agglomerate("single")],['Asha with Ben at 1.0', 'Chitra with Dev at 3.0', 'Asha+Ben with Chitra+Dev at 4.0', 'Esha with Asha+Ben+Chitra+Dev at 5.099'])
check("complete", [f"{'+'.join(a)} with {'+'.join(b)} at {h}" for a, b, h in agglomerate("complete")],['Asha with Ben at 1.0', 'Chitra with Dev at 3.0', 'Asha+Ben with Chitra+Dev at 5.0', 'Esha with Asha+Ben+Chitra+Dev at 9.055'])
check("average", [f"{'+'.join(a)} with {'+'.join(b)} at {h}" for a, b, h in agglomerate("average")],['Asha with Ben at 1.0', 'Chitra with Dev at 3.0', 'Asha+Ben with Chitra+Dev at 4.399', 'Esha with Asha+Ben+Chitra+Dev at 7.135'])
check("centroid", [f"{'+'.join(a)} with {'+'.join(b)} at {h}" for a, b, h in agglomerate("centroid")],['Asha with Ben at 1.0', 'Chitra with Dev at 3.0', 'Asha+Ben with Chitra+Dev at 4.123', 'Esha with Asha+Ben+Chitra+Dev at 7.0'])
check("ward, as growth of squared spread", [f"{'+'.join(a)} with {'+'.join(b)} at {h}" for a, b, h in agglomerate("ward")],['Asha with Ben at 0.5', 'Chitra with Dev at 4.5', 'Esha with Chitra+Dev at 16.833', 'Asha+Ben with Esha+Chitra+Dev at 39.367'])
check("centres of Asha+Ben and Chitra+Dev", [centre(("Asha", "Ben")), centre(("Chitra", "Dev"))],[0, 0.5, 4, 1.5])
check("ward first step by hand: 1 * 1 / 2 * 1^2", 1 * 1 / 2 * 1 ** 2,0.5)
from scipy.cluster.hierarchy import fcluster, linkage
import numpy as np
X = np.array(list(PEOPLE.values()), float)
check("scipy heights: single, complete, average", [[r(v) for v in linkage(X, m)[:, 2]] for m in ("single", "complete", "average")],[1, 3, 4, 5.099, 1, 3, 5, 9.055, 1, 3, 4.399, 7.135])
check("scipy ward heights", [r(v) for v in linkage(X, "ward")[:, 2]],[1, 3, 5.802, 8.873])
check("ward heights are the square root of 2 times our growth", [r(math.sqrt(2 * v)) for a, b, v in agglomerate("ward")],[1, 3, 5.802, 8.873])
check("cut single at 4.5: groups", list(fcluster(linkage(X, "single"), 4.5, "distance")),[1, 1, 1, 1, 2])
check("cut complete at 4.5: groups", list(fcluster(linkage(X, "complete"), 4.5, "distance")),[1, 1, 2, 2, 3])
# divisive: split all five into two by the largest gap along the first coordinate, then repeat
check("divisive first split, by 2-means", sorted(n for n in NAMES if PEOPLE[n][0] > 6.5),'Esha')
check("check yourself", [min(2, 5, 7), max(2, 5, 7), r((2 + 5 + 7) / 3)],[2, 7, 4.667])

finish()
