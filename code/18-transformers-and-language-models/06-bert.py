# Checks every number in 18-transformers-and-language-models/06-bert.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import random
rng = random.Random(0)
N = 1000
chosen = [i for i in range(N) if rng.random() < 0.15]
kinds = [rng.random() for _ in chosen]
mask = sum(k < 0.8 for k in kinds)
rand = sum(0.8 <= k < 0.9 for k in kinds)
same = sum(k >= 0.9 for k in kinds)
check("of 1000 tokens: chosen, then [MASK], random word, unchanged", [len(chosen), mask, rand, same],[160, 124, 14, 22])
check("expected: 150, 120, 15, 15", [N * 0.15, N * 0.15 * 0.8, N * 0.15 * 0.1, N * 0.15 * 0.1],[150, 120, 15, 15])
P = {"tea": 0.6, "coffee": 0.3, "milk": 0.1}
check("masked word loss if the answer is tea, and if it is milk", [r(-math.log(P["tea"]), 4), r(-math.log(P["milk"]), 4)],[0.5108, 2.3026])
check("classifier head on [CLS]: 768 numbers to 2 classes", 768 * 2 + 2,1538)
check("fine-tuning share: head parameters over BERT-base total", r((768 * 2 + 2) / 109482240, 7),1.4e-05)
check("check yourself", [r(0.15 * 200, 1), r(-math.log(0.5), 3)],[30, 0.693])

finish()
