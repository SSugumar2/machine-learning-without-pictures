# Checks every number in 17-recurrent-networks-and-sequences/06-encoder-decoder.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


# next-word chances given the words so far (a tiny decoder written as a table)
STEP1 = {"the": 0.5, "a": 0.4, "<end>": 0.1}
STEP2 = {"the": {"cat": 0.4, "dog": 0.3, "<end>": 0.3}, "a": {"cat": 0.9, "dog": 0.05, "<end>": 0.05}}


def score(seq):
    p = STEP1[seq[0]]
    if len(seq) > 1:
        p *= STEP2[seq[0]][seq[1]]
    return p


greedy1 = max(STEP1, key=STEP1.get)
greedy2 = max(STEP2[greedy1], key=STEP2[greedy1].get)
check("greedy: words and chance", [greedy1, greedy2, r(score([greedy1, greedy2]), 3)],['the', 'cat', 0.2])
beam = sorted(STEP1, key=lambda w: -STEP1[w])[:2]
cands = [(a, b) for a in beam if a in STEP2 for b in STEP2[a]]
best2 = sorted(cands, key=lambda s: -score(s))[:2]
check("beam width 2: two best two-word sequences and their chances", [[a, b, r(score([a, b]), 3)] for a, b in best2],['a', 'cat', 0.36, 'the', 'cat', 0.2])
check("log chances add: ln 0.4 + ln 0.9", [r(math.log(0.4) + math.log(0.9), 4), r(math.log(0.36), 4)],[-1.0217, -1.0217])
# length penalty: average log chance per word
check("average log chance: 'a cat' against '<end>'", [r((math.log(0.4) + math.log(0.9)) / 2, 4), r(math.log(0.1) / 1, 4)],[-0.5108, -2.3026])
# teacher forcing: the decoder sees the true previous word while training
TRUE = ["a", "cat"]
check("training loss with teacher forcing: -ln P(a) - ln P(cat | a)", r(-math.log(STEP1["a"]) - math.log(STEP2["a"]["cat"]), 4),1.0217)
check("check yourself", [r(0.6 * 0.5, 2), r(0.3 * 0.9, 2)],[0.3, 0.27])

finish()
