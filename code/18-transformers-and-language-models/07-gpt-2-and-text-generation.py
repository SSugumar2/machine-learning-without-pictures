# Checks every number in 18-transformers-and-language-models/07-gpt-2-and-text-generation.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
WORDS = ["tea", "coffee", "juice", "water", "soup"]
LOGITS = np.array([2.0, 1.5, 0.5, 0.0, -1.0])


def softmax(z, t=1.0):
    e = np.exp((z - z.max()) / t)
    return e / e.sum()


p = softmax(LOGITS)
check("chances at temperature 1", [r(v, 3) for v in p],[0.496, 0.301, 0.111, 0.067, 0.025])
check("greedy picks", WORDS[int(np.argmax(p))],'tea')
check("temperature 0.5 and 2", [[r(v, 3) for v in softmax(LOGITS, 0.5)], [r(v, 3) for v in softmax(LOGITS, 2)]],[0.695, 0.256, 0.035, 0.013, 0.002, 0.352, 0.274, 0.166, 0.129, 0.079])
top2 = np.argsort(-p)[:2]
check("top-k with k 2: words and new chances", [WORDS[i] for i in top2] + [r(v, 3) for v in p[top2] / p[top2].sum()],['tea', 'coffee', 0.622, 0.378])
order = np.argsort(-p)
cum = np.cumsum(p[order])
keep = order[: int(np.searchsorted(cum, 0.9) + 1)]
check("top-p with p 0.9: running totals, words kept", [r(v, 3) for v in cum] + [WORDS[i] for i in keep],[0.496, 0.797, 0.908, 0.975, 1, 'tea', 'coffee', 'juice'])
SENT = [0.2, 0.5, 0.1, 0.4]
nll = -sum(math.log(x) for x in SENT) / len(SENT)
check("a sentence's word chances: average loss and perplexity", [r(nll, 4), r(math.exp(nll), 3)],[1.3804, 3.976])
rng = np.random.default_rng(0)
draws = rng.choice(5, size=10000, p=p)
check("sampling 10000 times: share of tea", r(float((draws == 0).mean()), 2),0.5)
check("check yourself", [r(float(softmax(np.array([1.0, 1.0]))[0]), 2), r(math.exp(-math.log(0.25)), 1)],[0.5, 4])

finish()
