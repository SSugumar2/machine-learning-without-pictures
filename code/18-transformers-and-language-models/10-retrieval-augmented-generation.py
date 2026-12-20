# Checks every number in 18-transformers-and-language-models/10-retrieval-augmented-generation.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
TEXT = ("The library opens at nine in the morning. It closes at six in the evening. "
        "Members can borrow five books at a time. Books are lent for two weeks. "
        "Late returns cost ten rupees a day. The reading room is quiet and has free wifi.")
WORDS = TEXT.split()


def chunks(words, size, overlap):
    out, step = [], size - overlap
    for s in range(0, len(words), step):
        out.append(" ".join(words[s:s + size]))
        if s + size >= len(words):
            break
    return out


CH = chunks(WORDS, 12, 4)
check("words, chunks of 12 with overlap 4", [len(WORDS), len(CH)],[45, 6])
vec = TfidfVectorizer().fit(CH)
M = vec.transform(CH)
q = vec.transform(["how much is the fine for late books"])
sims = (M @ q.T).toarray().ravel()
best = np.argsort(-sims)[:2]
check("similarity of the question to each chunk", [r(v, 3) for v in sims],[0.151, 0.204, 0.346, 0.29, 0.264, 0])
check("best two chunks", [int(i) for i in best],[2, 3])
check("the best chunk", CH[best[0]],'can borrow five books at a time. Books are lent for two')
prompt = "Answer using only this context:\n" + "\n".join(CH[i] for i in best) + "\nQuestion: how much is the fine for late books?"
check("prompt length in words", len(prompt.split()),38)
check("recall at 2 if chunk 3 holds the answer", int(3 in best),1)
check("check yourself", len(chunks([str(i) for i in range(20)], 10, 5)),3)

finish()
