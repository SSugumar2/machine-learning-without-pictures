# Checks every number in 11-text-and-topics/05-text-summarisation.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import re
DOC = [
    "The monsoon brought heavy rain to the city.",
    "Heavy rain flooded many roads in the city.",
    "Schools stayed closed because roads were flooded.",
    "The cricket match was also cancelled.",
    "Officials expect the rain to stop by Friday.",
]
STOP = {"the", "to", "in", "by", "was", "were", "also", "because", "many", "of", "a"}


def words(s):
    return [w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP]


freq = {}
for s in DOC:
    for w in words(s):
        freq[w] = freq.get(w, 0) + 1
top = max(freq.values())
check("most frequent words", sorted([w for w, c in freq.items() if c >= 2]),['city', 'flooded', 'heavy', 'rain', 'roads'])
check("their counts", [freq[w] for w in sorted([w for w, c in freq.items() if c >= 2])],[2, 2, 2, 3, 2])
scores = [sum(freq[w] / top for w in words(s)) / len(words(s)) for s in DOC]
check("frequency score of each sentence (average of word weights)", [r(v) for v in scores],[0.6, 0.733, 0.467, 0.333, 0.467])
best2 = sorted(sorted(range(5), key=lambda i: -scores[i])[:2])
check("two best sentences, in document order", [i + 1 for i in best2],[1, 2])


def sim(a, b):
    wa, wb = set(words(a)), set(words(b))
    if len(wa) < 2 or len(wb) < 2:
        return 0.0
    return len(wa & wb) / (math.log(len(wa)) + math.log(len(wb)))


check("shared words of sentences 1 and 2", sorted(set(words(DOC[0])) & set(words(DOC[1]))),['city', 'heavy', 'rain'])
check("similarity 1-2, 2-3, 1-4", [r(sim(DOC[0], DOC[1])), r(sim(DOC[1], DOC[2])), r(sim(DOC[0], DOC[3]))],[0.932, 0.621, 0])
import networkx as nx
G = nx.Graph()
G.add_nodes_from(range(5))
for i in range(5):
    for j in range(i + 1, 5):
        w = sim(DOC[i], DOC[j])
        if w > 0:
            G.add_edge(i, j, weight=w)
pr = nx.pagerank(G, alpha=0.85, weight="weight")
check("textrank scores", [r(pr[i]) for i in range(5)],[0.268, 0.397, 0.149, 0.036, 0.149])
check("two best by textrank, in order", sorted(i + 1 for i in sorted(pr, key=pr.get, reverse=True)[:2]),[1, 2])
check("check yourself", [r((1 + 0.5) / 2, 2)],0.75)

finish()
