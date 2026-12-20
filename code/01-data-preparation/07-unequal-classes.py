# Checks every number in 01-data-preparation/07-unequal-classes.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


NORMAL = [(1, 1), (2, 1), (1, 2), (2, 2), (3, 1), (3, 2), (2, 3), (1, 3)]
FRAUD = [(6, 5), (8, 6)]


def oversample(rows, times):
    return rows * times


def undersample(rows, keep_every):
    return rows[::keep_every]


def smote_point(a, b, share):
    """A new point on the straight line from a to b."""
    return tuple(x + share * (y - x) for x, y in zip(a, b))


def weights(counts):
    total = sum(counts.values())
    return {k: total / (len(counts) * n) for k, n in counts.items()}


check("counts and share", [len(NORMAL), len(FRAUD), 2 / 10],[8, 2, 0.2])
check("oversample fraud 4 times", len(oversample(FRAUD, 4)),8)
check("undersample normal, keep every 4th", undersample(NORMAL, 4),[1, 1, 3, 1])
check("smote points at 0.25, 0.5, 0.75", [smote_point(FRAUD[0], FRAUD[1], s) for s in (0.25, 0.5, 0.75)],[6.5, 5.25, 7, 5.5, 7.5, 5.75])
check("balanced weights", list(weights({"normal": 8, "fraud": 2}).values()),[0.625, 2.5])
check("total weight per class", [8 * 0.625, 2 * 2.5],[5, 5])
check("lazy model accuracy and recall", [8 / 10, 0 / 2],[0.8, 0])
check("balanced accuracy of the lazy model", (1 + 0) / 2,0.5)
check("smote 10000 in from 100 neighbours", [100 * 5, 9900 / 100],[500, 99])
check("check yourself", [list(weights({"a": 90, "b": 10}).values()), smote_point((0, 0), (4, 2), 0.5)],[0.5555555556, 5, 2, 1])

finish()
