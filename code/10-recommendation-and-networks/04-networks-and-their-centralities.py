# Checks every number in 10-recommendation-and-networks/04-networks-and-their-centralities.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import networkx as nx
LINKS = [("Asha", "Ben"), ("Asha", "Chitra"), ("Ben", "Chitra"), ("Chitra", "Dev"), ("Dev", "Esha"), ("Esha", "Farid"), ("Dev", "Farid")]
PEOPLE = ["Asha", "Ben", "Chitra", "Dev", "Esha", "Farid"]
nbr = {p: set() for p in PEOPLE}
for a, b in LINKS:
    nbr[a].add(b)
    nbr[b].add(a)


def hops(src):
    dist, frontier = {src: 0}, [src]
    while frontier:
        nxt = []
        for p in frontier:
            for q in sorted(nbr[p]):
                if q not in dist:
                    dist[q] = dist[p] + 1
                    nxt.append(q)
        frontier = nxt
    return dist


check("friends of each", [len(nbr[p]) for p in PEOPLE],[2, 2, 3, 3, 2, 2])
check("degree centrality (friends / 5)", [r(len(nbr[p]) / 5) for p in PEOPLE],[0.4, 0.4, 0.6, 0.6, 0.4, 0.4])
check("hops from asha", [hops("Asha")[p] for p in PEOPLE],[0, 1, 1, 2, 3, 3])
check("closeness (5 / total hops)", [r(5 / sum(hops(p).values())) for p in PEOPLE],[0.5, 0.5, 0.714, 0.714, 0.5, 0.5])


def all_shortest(s, t):
    paths = [[s]]
    d = hops(s)[t]
    for _ in range(d):
        paths = [p + [q] for p in paths for q in sorted(nbr[p[-1]]) if hops(q)[t] == d - len(p)]
    return paths


def betweenness(v):
    total = 0.0
    for i, s in enumerate(PEOPLE):
        for t in PEOPLE[i + 1:]:
            if v in (s, t):
                continue
            ps = all_shortest(s, t)
            total += sum(v in p for p in ps) / len(ps)
    return total


check("shortest paths asha to farid", all_shortest("Asha", "Farid"),['Asha', 'Chitra', 'Dev', 'Farid'])
check("betweenness (pairs through)", [r(betweenness(p)) for p in PEOPLE],[0, 0, 6, 6, 0, 0])
check("betweenness scaled by 10 pairs", [r(betweenness(p) / 10) for p in PEOPLE],[0, 0, 0.6, 0.6, 0, 0])
x = {p: 1.0 for p in PEOPLE}
for _ in range(200):
    y = {p: sum(x[q] for q in nbr[p]) for p in PEOPLE}
    norm = math.sqrt(sum(v * v for v in y.values()))
    x = {p: v / norm for p, v in y.items()}
check("eigenvector centrality", [r(x[p]) for p in PEOPLE],[0.354, 0.354, 0.5, 0.5, 0.354, 0.354])
check("first round: sum of friends' ones", [len(nbr[p]) for p in PEOPLE],[2, 2, 3, 3, 2, 2])
G = nx.Graph(LINKS)
check("same as networkx: closeness, betweenness, eigenvector", [[r(nx.closeness_centrality(G)[p]) for p in PEOPLE], [r(nx.betweenness_centrality(G)[p]) for p in PEOPLE], [r(nx.eigenvector_centrality(G, max_iter=1000)[p]) for p in PEOPLE]],[0.5, 0.5, 0.714, 0.714, 0.5, 0.5, 0, 0, 0.6, 0.6, 0, 0, 0.354, 0.354, 0.5, 0.5, 0.354, 0.354])
D = nx.DiGraph([("Asha", "Ben"), ("Ben", "Chitra"), ("Asha", "Chitra"), ("Dev", "Chitra")])
check("directed: in and out degree of chitra and asha", [D.in_degree("Chitra"), D.out_degree("Chitra"), D.in_degree("Asha"), D.out_degree("Asha")],[3, 0, 0, 2])
check("check yourself", [r(3 / 5), r(5 / 8)],[0.6, 0.625])

finish()
