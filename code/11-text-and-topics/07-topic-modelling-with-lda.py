# Checks every number in 11-text-and-topics/07-topic-modelling-with-lda.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import random
DOCS = [
    "ball goal team ball goal", "team match goal ball team", "rain cloud wind rain",
    "cloud rain storm wind cloud", "goal team rain match", "wind storm cloud ball",
]
D = [d.split() for d in DOCS]
VOCAB = sorted({w for d in D for w in d})
V, K, ALPHA, BETA = len(VOCAB), 2, 0.1, 0.1
rng = random.Random(1)
z = [[rng.randrange(K) for _ in d] for d in D]
ndk = [[0] * K for _ in D]
nkw = [{w: 0 for w in VOCAB} for _ in range(K)]
nk = [0] * K
for di, d in enumerate(D):
    for w, k in zip(d, z[di]):
        ndk[di][k] += 1
        nkw[k][w] += 1
        nk[k] += 1


def weights(di, w):
    return [(ndk[di][k] + ALPHA) * (nkw[k][w] + BETA) / (nk[k] + V * BETA) for k in range(K)]


# one probability by hand, before sampling: word 0 of document 0, with that word removed first
w0, k0 = D[0][0], z[0][0]
ndk[0][k0] -= 1
nkw[k0][w0] -= 1
nk[k0] -= 1
wt = weights(0, w0)
check("counts used: doc 0 topics, topic counts of 'ball', topic sizes", [ndk[0], [nkw[k][w0] for k in range(K)], nk],[2, 2, 2, 1, 13, 13])
check("chance of each topic for the first word", [r(v / sum(wt)) for v in wt],[0.656, 0.344])
ndk[0][k0] += 1
nkw[k0][w0] += 1
nk[k0] += 1
for sweep in range(300):
    for di, d in enumerate(D):
        for i, w in enumerate(d):
            k = z[di][i]
            ndk[di][k] -= 1
            nkw[k][w] -= 1
            nk[k] -= 1
            wt = weights(di, w)
            k = rng.choices(range(K), weights=wt)[0]
            z[di][i] = k
            ndk[di][k] += 1
            nkw[k][w] += 1
            nk[k] += 1
order = sorted(range(K), key=lambda k: -nkw[k]["goal"])
check("top 4 words of each topic", [sorted(VOCAB, key=lambda w: -nkw[k][w])[:4] for k in order],['ball', 'goal', 'team', 'match', 'cloud', 'rain', 'wind', 'storm'])
check("topic mixture of each document (share of sport topic)", [r((ndk[di][order[0]] + ALPHA) / (len(d) + K * ALPHA), 2) for di, d in enumerate(D)],[0.98, 0.98, 0.02, 0.02, 0.98, 0.26])


def umass(a, b):
    both = sum(a in d and b in d for d in D)
    only_b = sum(b in d for d in D)
    return math.log((both + 1) / only_b)


check("umass coherence: goal with team, rain with goal", [r(umass("goal", "team")), r(umass("rain", "goal"))],[0.288, -0.405])
check("check yourself", [r((2 + 0.1) * (3 + 0.1) / (10 + 1)), r((0 + 0.1) * (1 + 0.1) / (8 + 1))],[0.592, 0.012])

finish()
