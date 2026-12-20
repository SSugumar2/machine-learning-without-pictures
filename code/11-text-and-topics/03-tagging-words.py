# Checks every number in 11-text-and-topics/03-tagging-words.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


TAGS = ["N", "V"]
START = {"N": 0.7, "V": 0.3}
TRANS = {"N": {"N": 0.3, "V": 0.7}, "V": {"N": 0.8, "V": 0.2}}
EMIT = {"N": {"they": 0.4, "fish": 0.4, "can": 0.2}, "V": {"they": 0.0, "fish": 0.5, "can": 0.5}}
SENT = ["they", "can", "fish"]


def viterbi(words):
    best = [{t: (START[t] * EMIT[t][words[0]], None) for t in TAGS}]
    for w in words[1:]:
        row = {}
        for t in TAGS:
            prev = max(TAGS, key=lambda p: best[-1][p][0] * TRANS[p][t])
            row[t] = (best[-1][prev][0] * TRANS[prev][t] * EMIT[t][w], prev)
        best.append(row)
    last = max(TAGS, key=lambda t: best[-1][t][0])
    path = [last]
    for row in reversed(best[1:]):
        path.append(row[path[-1]][1])
    return list(reversed(path)), best


path, table = viterbi(SENT)
check("step 1 scores N, V", [r(table[0][t][0], 4) for t in TAGS],[0.28, 0])
check("step 2 scores N, V", [r(table[1][t][0], 4) for t in TAGS],[0.0168, 0.098])
check("step 2 best previous for N, V", [table[1][t][1] for t in TAGS],['N', 'N'])
check("step 3 scores N, V", [r(table[2][t][0], 4) for t in TAGS],[0.0314, 0.0098])
check("best tags", path,['N', 'V', 'N'])
import itertools


def score(tags):
    p = START[tags[0]] * EMIT[tags[0]][SENT[0]]
    for a, b, w in zip(tags, tags[1:], SENT[1:]):
        p *= TRANS[a][b] * EMIT[b][w]
    return p


allp = {"".join(t): score(t) for t in itertools.product(TAGS, repeat=3)}
check("all 8 tag sequences, best by brute force", [max(allp, key=allp.get), r(max(allp.values()), 4)],['NVN', 0.0314])
check("sequences to try by brute force: 10 words, 2 tags and 40 tags", [2 ** 10, 40 ** 10],[1024, 10485760000000000])
check("viterbi work: 10 words, 40 tags", 10 * 40 * 40,16000)
# Lesk: choose the sense of "bank" whose definition shares most words with the sentence
SENSES = {"money": "an institution where people keep money and take loans",
          "river": "the sloping land beside a river or lake"}
CONTEXT = "we sat on the bank of the river and watched the water"
STOP = {"the", "of", "and", "a", "or", "on", "where", "we", "an"}


def overlap(defn):
    return len((set(defn.split()) - STOP) & (set(CONTEXT.split()) - STOP))


check("lesk overlaps: money, river", [overlap(SENSES["money"]), overlap(SENSES["river"])],[0, 1])
# BIO tags for named entities
toks = ["Asha", "works", "in", "New", "Delhi", "for", "Mango", "Labs"]
bio = ["B-PER", "O", "O", "B-LOC", "I-LOC", "O", "B-ORG", "I-ORG"]


def entities(toks, bio):
    out = []
    for t, tag in zip(toks, bio):
        if tag.startswith("B-"):
            out.append([t, tag[2:]])
        elif tag.startswith("I-"):
            out[-1][0] += " " + t
    return [f"{name}: {kind}" for name, kind in out]


check("entities read from BIO tags", entities(toks, bio),['Asha: PER', 'New Delhi: LOC', 'Mango Labs: ORG'])
check("check yourself", [r(0.7 * 0.4, 2), r(0.28 * 0.7 * 0.5, 3)],[0.28, 0.098])

finish()
