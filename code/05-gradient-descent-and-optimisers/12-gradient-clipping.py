# Checks every number in 05-gradient-descent-and-optimisers/12-gradient-clipping.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def clip_by_value(gradient, limit):
    return [max(-limit, min(limit, g)) for g in gradient]


def clip_by_norm(gradient, limit):
    length = math.sqrt(sum(g * g for g in gradient))
    if length <= limit:
        return list(gradient)
    return [g * limit / length for g in gradient]


G = [30.0, 4.0, -40.0]
size = lambda v: math.sqrt(sum(g * g for g in v))
check("length", r(size(G), 2),50.16)
check("by value 5", clip_by_value(G, 5),[5, 4, -5])
check("by norm 5", [[r(g, 3) for g in clip_by_norm(G, 5)], r(size(clip_by_norm(G, 5)))],[2.99, 0.399, -3.987, 5])
check("factor", r(5 / size(G), 4),0.0997)
check("ratio of parts 3 and 1", [-40 / 30, r(clip_by_norm(G, 5)[2] / clip_by_norm(G, 5)[0], 4), clip_by_value(G, 5)[2] / clip_by_value(G, 5)[0]],[-1.3333333333, -1.3333, -1])
check("small gradient is left alone", [clip_by_norm([0.3, 0.4], 5)],[0.3, 0.4])
a, b = [3.0, 4.0], [12.0]
whole = size(a + b)
check("two layers together", [whole, [r(g, 3) for g in clip_by_norm(a + b, 6.5)]],[13, 1.5, 2, 6])
check("two layers one by one", [clip_by_norm(a, 6.5), clip_by_norm(b, 6.5)],[3, 4, 6.5])
check("growth over 20 steps", [r(1.5 ** 20, 0), r(0.5 ** 20, 7)],[3325, 1e-06])
check("jump at a cliff", [1 - 0.1 * 500, 1 - 0.1 * clip_by_norm([500.0], 1)[0]],[-49, 0.9])
check("check yourself", [clip_by_norm([6.0, 8.0], 5), clip_by_value([6.0, 8.0], 5)],[3, 4, 5, 5])

finish()
