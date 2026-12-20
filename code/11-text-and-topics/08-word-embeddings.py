# Checks every number in 11-text-and-topics/08-word-embeddings.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


SENT = "the cat sat on the mat".split()


def pairs(words, window):
    out = []
    for i, w in enumerate(words):
        for j in range(max(0, i - window), min(len(words), i + window + 1)):
            if j != i:
                out.append((w, words[j]))
    return out


check("skip-gram pairs, window 1", [f"{a} {b}" for a, b in pairs(SENT, 1)],['the cat', 'cat the', 'cat sat', 'sat cat', 'sat on', 'on sat', 'on the', 'the on', 'the mat', 'mat the'])
check("number of pairs, window 2", len(pairs(SENT, 2)),18)
check("cbow: context of 'sat', window 1", [SENT[1], SENT[3]],['cat', 'on'])
# tiny vectors: centre word 'cat', its context word 'sat', and two random negative words
v_cat = [0.5, 0.1]
u_sat = [0.4, 0.3]
negs = {"mat": [0.1, -0.2], "on": [-0.3, 0.2]}


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


check("dot of cat and sat, its sigmoid", [r(dot(v_cat, u_sat), 3), r(sigmoid(dot(v_cat, u_sat)), 4)],[0.23, 0.5572])
loss = -math.log(sigmoid(dot(v_cat, u_sat))) - sum(math.log(sigmoid(-dot(v_cat, u))) for u in negs.values())
check("negative sampling loss", r(loss, 4),1.9233)
# gradient on v_cat: (sigmoid(v.u) - 1) * u for the true pair, sigmoid(v.u_neg) * u_neg for each negative
g = [(sigmoid(dot(v_cat, u_sat)) - 1) * a for a in u_sat]
for u in negs.values():
    g = [gi + sigmoid(dot(v_cat, u)) * a for gi, a in zip(g, u)]
check("gradient on cat's vector", [r(v, 4) for v in g],[-0.2666, -0.1408])
new_cat = [a - 0.5 * b for a, b in zip(v_cat, g)]
check("cat's vector after a step of 0.5", [r(v, 4) for v in new_cat],[0.6333, 0.1704])
loss2 = -math.log(sigmoid(dot(new_cat, u_sat))) - sum(math.log(sigmoid(-dot(new_cat, u))) for u in negs.values())
check("loss after the step", r(loss2, 4),1.8786)
check("negative sampling chance uses count^0.75: counts 100 and 1", [r(100 ** 0.75 / (100 ** 0.75 + 1), 3), r(1 / (100 ** 0.75 + 1), 3)],[0.969, 0.031])
# GloVe weighting of co-occurrence counts
check("glove weight f(x) for x 1, 10, 100, 500", [r(min(1, (x / 100) ** 0.75), 3) for x in (1, 10, 100, 500)],[0.032, 0.178, 1, 1])
co = {}
for a, b in pairs(SENT, 1):
    co[(a, b)] = co.get((a, b), 0) + 1
check("co-occurrence count of (the, cat), (on, the), (the, mat)", [co.get(("the", "cat"), 0), co.get(("on", "the"), 0), co.get(("the", "mat"), 0)],[1, 1, 1])


def char_ngrams(word, n=3):
    w = "<" + word + ">"
    return [w[i:i + n] for i in range(len(w) - n + 1)]


check("fasttext 3-grams of where", char_ngrams("where"),['<wh', 'whe', 'her', 'ere', 're>'])
check("fasttext 3-grams of here", char_ngrams("here"),['<he', 'her', 'ere', 're>'])
check("shared 3-grams", sorted(set(char_ngrams("where")) & set(char_ngrams("here"))),['ere', 'her', 're>'])
king, man, woman = [0.9, 0.8], [0.5, 0.1], [0.5, 0.9]
check("king - man + woman", [r(k - m + w) for k, m, w in zip(king, man, woman)],[0.9, 1.6])
queen, apple = [0.9, 1.5], [0.1, 0.0]
target = [k - m + w for k, m, w in zip(king, man, woman)]


def cosine(a, b):
    return dot(a, b) / math.sqrt(dot(a, a) * dot(b, b))


check("cosine of the result with queen and apple", [r(cosine(target, queen)), r(cosine(target, apple))],[1, 0.49])
check("check yourself", [len(pairs("a b c".split(), 1)), r(sigmoid(0), 2)],[4, 0.5])

finish()
