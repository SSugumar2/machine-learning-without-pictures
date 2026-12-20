# Checks every number in 01-data-preparation/01-types-of-learning-and-the-project-steps.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


WEIGHT = [1, 2, 3, 6, 7, 8, 2.5, 6.5]            # fruits, in units of 50 grams
LABEL = ["lime", "lime", None, "mango", None, None, None, "mango"]


def nearest_label(x, known):
    best = min(known, key=lambda pair: abs(pair[0] - x))
    return best[1]


def spread_labels(weights, labels):
    """Semi-supervised: give each unlabelled fruit the label of its nearest labelled one, nearest first."""
    labels = list(labels)
    while None in labels:
        known = [(w, l) for w, l in zip(weights, labels) if l is not None]
        waiting = [i for i, l in enumerate(labels) if l is None]
        i = min(waiting, key=lambda k: min(abs(weights[k] - w) for w, _ in known))
        labels[i] = nearest_label(weights[i], known)
    return labels


def two_groups(weights):
    """Unsupervised: cut the sorted weights at the largest gap."""
    s = sorted(weights)
    gaps = [b - a for a, b in zip(s, s[1:])]
    cut = gaps.index(max(gaps))
    return s[:cut + 1], s[cut + 1:]


check("labelled share", sum(l is not None for l in LABEL) / len(LABEL),0.5)
check("semi-supervised labels", [l == "mango" for l in spread_labels(WEIGHT, LABEL)],[False, False, False, True, True, True, False, True])
check("unsupervised groups", list(two_groups(WEIGHT)),[1, 2, 2.5, 3, 6, 6.5, 7, 8])
check("largest gap", 6 - 3,3)
SEQ = [2, 4, 6, 8, 10]
check("self-supervised: hide one, guess from neighbours", (SEQ[1] + SEQ[3]) / 2,6)
check("rewards", [sum([-1, -1, -1, 10]), sum([-1, -1, -1, -1, -1, 10])],[7, 5])
check("split 1000 rows 80 20", [1000 * 0.8, 1000 * 0.2],[800, 200])
check("check yourself", [3 + 4, 30 / 120],[7, 0.25])

finish()
