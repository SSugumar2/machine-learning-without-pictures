# Checks every number in 11-text-and-topics/01-preparing-text.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import re
TEXT = "The children were running to the U.S. office, and they didn't stop!"


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


check("split on spaces", TEXT.split(),['The', 'children', 'were', 'running', 'to', 'the', 'U.S.', 'office,', 'and', 'they', "didn't", 'stop!'])
check("lower case words, punctuation dropped", words(TEXT),['the', 'children', 'were', 'running', 'to', 'the', 'u', 's', 'office', 'and', 'they', "didn't", 'stop'])
STOP = {"the", "to", "and", "they", "were", "a", "of"}
kept = [w for w in words(TEXT) if w not in STOP]
check("after removing stop words", kept,['children', 'running', 'u', 's', 'office', "didn't", 'stop'])
from nltk.stem import PorterStemmer
ps = PorterStemmer()
check("porter stems", [ps.stem(w) for w in ["running", "runs", "ran", "studies", "studying", "connection", "connected", "children", "university", "universe"]],['run', 'run', 'ran', 'studi', 'studi', 'connect', 'connect', 'children', 'univers', 'univers'])
LEMMA = {"running": "run", "ran": "run", "children": "child", "were": "be", "better": "good", "studies": "study"}
check("lemmas from a dictionary", [LEMMA.get(w, w) for w in ["running", "ran", "children", "were", "better", "studies"]],['run', 'run', 'child', 'be', 'good', 'study'])
toks = ["i", "do", "not", "like", "it"]
check("bigrams", [" ".join(toks[i:i + 2]) for i in range(len(toks) - 1)],['i do', 'do not', 'not like', 'like it'])
check("trigrams", [" ".join(toks[i:i + 3]) for i in range(len(toks) - 2)],['i do not', 'do not like', 'not like it'])
check("count of n-grams in 100 words: 1, 2, 3", [100, 99, 98],[100, 99, 98])
# byte pair encoding on a tiny corpus
corpus = {"l o w </w>": 5, "l o w e r </w>": 2, "n e w e s t </w>": 6, "w i d e s t </w>": 3}


def pair_counts(c):
    counts = {}
    for word, n in c.items():
        s = word.split()
        for a, b in zip(s, s[1:]):
            counts[(a, b)] = counts.get((a, b), 0) + n
    return counts


def merge(c, pair):
    out = {}
    for word, n in c.items():
        s = word.split()
        i, new = 0, []
        while i < len(s):
            if i < len(s) - 1 and (s[i], s[i + 1]) == pair:
                new.append(s[i] + s[i + 1])
                i += 2
            else:
                new.append(s[i])
                i += 1
        out[" ".join(new)] = n
    return out


merges = []
c = corpus
for _ in range(4):
    pc = pair_counts(c)
    best = max(sorted(pc), key=lambda p: pc[p])
    merges.append((best[0] + best[1], pc[best]))
    c = merge(c, best)
check("first four merges and their counts", [f"{m} {n}" for m, n in merges],['es 9', 'est 9', 'est</w> 9', 'lo 7'])
check("words after four merges", list(c),['lo w </w>', 'lo w e r </w>', 'n e w est</w>', 'w i d est</w>'])
check("check yourself", [ps.stem("playing"), " ".join(["new", "york", "city"][0:2])],['play', 'new york'])

finish()
