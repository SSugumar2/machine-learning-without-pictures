# Checks every number in 04-measuring-a-model/05-metrics-for-many-classes.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


# rows: true class, columns: predicted class.  0 cat, 1 dog, 2 cow
TABLE = [[40, 8, 2],
         [10, 25, 5],
         [0, 2, 8]]


def per_class(table):
    k = len(table)
    out = []
    for c in range(k):
        tp = table[c][c]
        predicted = sum(table[i][c] for i in range(k))
        real = sum(table[c])
        p, rc = tp / predicted, tp / real
        out.append((p, rc, 2 * p * rc / (p + rc), real))
    return out


def averages(table):
    rows = per_class(table)
    n = sum(map(sum, table))
    macro = [sum(row[i] for row in rows) / len(rows) for i in range(3)]
    weighted = [sum(row[i] * row[3] for row in rows) / n for i in range(3)]
    micro = sum(table[c][c] for c in range(len(table))) / n
    return macro, weighted, micro


def top_k(scores, truth, k):
    hits = 0
    for s, t in zip(scores, truth):
        best = sorted(range(len(s)), key=lambda c: -s[c])[:k]
        hits += t in best
    return hits / len(truth)


check("per class precision, recall, f1", [[r(v, 3) for v in row[:3]] for row in per_class(TABLE)],[0.8, 0.8, 0.8, 0.714, 0.625, 0.667, 0.533, 0.8, 0.64])
mac, wei, mic = averages(TABLE)
check("macro", [r(v, 3) for v in mac],[0.683, 0.742, 0.702])
check("weighted", [r(v, 3) for v in wei],[0.739, 0.73, 0.731])
check("micro and accuracy", [r(mic, 3), 73 / 100],[0.73, 0.73])
S = [[0.5, 0.3, 0.2], [0.4, 0.35, 0.25], [0.1, 0.2, 0.7], [0.3, 0.6, 0.1]]
T = [0, 1, 0, 2]
check("top 1 and top 2", [top_k(S, T, 1), top_k(S, T, 2)],[0.25, 0.5])
import numpy as np
from sklearn.metrics import f1_score
y_true = sum(([i] * sum(TABLE[i]) for i in range(3)), [])
y_pred = sum(([j] * TABLE[i][j] for i in range(3) for j in range(3)), [])
check("same as scikit-learn", [r(f1_score(y_true, y_pred, average=a), 3) for a in ("macro", "weighted", "micro")],[0.702, 0.731, 0.73])
check("check yourself", [r((0.9 + 0.3) / 2, 2)],0.6)

finish()
