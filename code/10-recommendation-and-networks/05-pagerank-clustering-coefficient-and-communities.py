# Checks every number in 10-recommendation-and-networks/05-pagerank-clustering-coefficient-and-communities.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import networkx as nx
PAGES = ["A", "B", "C", "D"]
OUT = {"A": ["B", "C"], "B": ["C"], "C": ["A"], "D": ["C"]}
DAMP = 0.85


def pagerank(rounds):
    pr = {p: 1 / 4 for p in PAGES}
    history = [pr]
    for _ in range(rounds):
        new = {}
        for p in PAGES:
            incoming = sum(pr[q] / len(OUT[q]) for q in PAGES if p in OUT[q])
            new[p] = (1 - DAMP) / 4 + DAMP * incoming
        pr = new
        history.append(pr)
    return history


h = pagerank(100)
check("round 1", [r(h[1][p], 4) for p in PAGES],[0.25, 0.1437, 0.5687, 0.0375])
check("round 1 for C by hand", r(0.15 / 4 + 0.85 * (0.25 / 2 + 0.25 / 1 + 0.25 / 1), 4),0.5687)
check("round 2", [r(h[2][p], 4) for p in PAGES],[0.5209, 0.1437, 0.2978, 0.0375])
check("final", [r(h[-1][p], 3) for p in PAGES],[0.373, 0.196, 0.394, 0.038])
check("they add up to 1", r(sum(h[-1].values()), 6),1)
check("same as networkx", [r(nx.pagerank(nx.DiGraph([(a, b) for a in OUT for b in OUT[a]]), alpha=0.85)[p], 3) for p in PAGES],[0.373, 0.196, 0.394, 0.038])
import random
rng = random.Random(0)
visits = {p: 0 for p in PAGES}
at = "A"
for _ in range(200000):
    visits[at] += 1
    at = rng.choice(PAGES) if rng.random() > DAMP else rng.choice(OUT[at])
check("walker shares", [r(visits[p] / 200000, 2) for p in PAGES],[0.37, 0.2, 0.39, 0.04])
# clustering coefficient and communities on the friends network
LINKS = [("Asha", "Ben"), ("Asha", "Chitra"), ("Ben", "Chitra"), ("Chitra", "Dev"), ("Dev", "Esha"), ("Esha", "Farid"), ("Dev", "Farid")]
G = nx.Graph(LINKS)
PEOPLE = ["Asha", "Ben", "Chitra", "Dev", "Esha", "Farid"]
check("friends linked among chitra's 3 friends, possible pairs", [sum(G.has_edge(a, b) for a, b in [("Asha", "Ben"), ("Asha", "Dev"), ("Ben", "Dev")]), 3],[1, 3])
check("clustering coefficient of each", [r(nx.clustering(G)[p]) for p in PEOPLE],[1, 1, 0.333, 0.333, 1, 1])
check("average clustering", r(nx.average_clustering(G)),0.778)


def modularity(groups):
    m = len(LINKS)
    total = 0.0
    for g in groups:
        inside = sum(1 for a, b in LINKS if a in g and b in g)
        deg = sum(G.degree(p) for p in g)
        total += inside / m - (deg / (2 * m)) ** 2
    return total


good = [{"Asha", "Ben", "Chitra"}, {"Dev", "Esha", "Farid"}]
bad = [{"Asha", "Dev", "Esha"}, {"Ben", "Chitra", "Farid"}]
check("modularity: two triangles, a mixed split, everyone together", [r(modularity(good)), r(modularity(bad)), r(modularity([set(PEOPLE)]))],[0.357, -0.214, 0])
check("same as networkx", r(nx.community.modularity(G, good)),0.357)
found = nx.community.louvain_communities(G, seed=0)
check("louvain finds", [", ".join(sorted(c)) for c in sorted(found, key=min)],['Asha, Ben, Chitra', 'Dev, Esha, Farid'])
check("check yourself", [r(1 / 3), r(0.15 / 3 + 0.85 * 0.5, 3)],[0.333, 0.475])

finish()
