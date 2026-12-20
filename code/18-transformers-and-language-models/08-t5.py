# Checks every number in 18-transformers-and-language-models/08-t5.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


TOKENS = "my sister drinks green tea every morning before work".split()
SPANS = [(2, 4), (6, 7)]          # "drinks green" and "morning"
inp, tgt, last, n = [], [], 0, 0
for a, b in SPANS:
    inp += TOKENS[last:a] + [f"<X{n}>"]
    tgt += [f"<X{n}>"] + TOKENS[a:b]
    last, n = b, n + 1
inp += TOKENS[last:]
tgt += [f"<X{n}>"]
check("input with sentinels", inp,['my', 'sister', '<X0>', 'tea', 'every', '<X1>', 'before', 'work'])
check("target", tgt,['<X0>', 'drinks', 'green', '<X1>', 'morning', '<X2>'])
check("words hidden, share of all", [sum(b - a for a, b in SPANS), r(sum(b - a for a, b in SPANS) / len(TOKENS), 3)],[3, 0.333])
check("for 500 tokens at 15 percent with average span 3: hidden tokens, spans", [round(500 * 0.15), round(500 * 0.15 / 3)],[75, 25])
TASKS = [("translate English to German: That is good.", "Das ist gut."), ("summarize: the long article ...", "a short summary"), ("cola sentence: The car drived fast.", "unacceptable")]
check("every task is text in, text out: lengths of the three targets in words", [len(t.split()) for s, t in TASKS],[3, 3, 1])
check("check yourself", [r(0.15 * 1000 / 3, 0)],50)

finish()
