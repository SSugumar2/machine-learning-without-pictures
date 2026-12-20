# Checks every number in 03-loss-and-cost-functions/10-losses-on-distances.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge
import math


def r(v, n=3):
    return round(v, n) + 0.0


def distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def contrastive(d, same, margin=1.0):
    if same:
        return d ** 2
    return max(0, margin - d) ** 2


def triplet(anchor, positive, negative, margin=1.0):
    return max(0, distance(anchor, positive) - distance(anchor, negative) + margin)


def info_nce(similarity_positive, similarity_others, temperature):
    top = math.exp(similarity_positive / temperature)
    rest = sum(math.exp(s / temperature) for s in similarity_others)
    return -math.log(top / (top + rest))


def cosine_loss(a, b):
    zero = [0] * len(a)
    return 1 - sum(x * y for x, y in zip(a, b)) / (distance(a, zero) * distance(b, zero))


check("contrastive", [r(contrastive(0.5, True)), r(contrastive(0.4, False)), r(contrastive(1.5, False))],[0.25, 0.36, 0])
A, B, C = (1, 1), (2, 1), (1, 2.5)
check("triplet distances", [distance(A, B), distance(A, C)],[1, 1.5])
check("triplet", [triplet(A, B, C), triplet(A, B, (1, 4)), triplet(A, B, (1, 1.5))],[0.5, 0, 1.5])
check("after moving", [distance(A, (1.75, 1)), distance(A, (1, 2.75)), triplet(A, (1.75, 1), (1, 2.75))],[0.75, 1.75, 0])
check("cosine loss", [r(cosine_loss((1, 0), (1, 1))), r(cosine_loss((1, 2), (2, 4))), r(cosine_loss((1, 0), (-1, 0)))],[0.293, 0, 2])
def shares(t):
    v = [math.exp(s / t) for s in (0.8, 0.3, 0.1)]
    return [r(x / sum(v)) for x in v]
check("infonce scores, temperature 0.5", [r(s / 0.5) for s in (0.8, 0.3, 0.1)],[1.6, 0.6, 0.2])
check("infonce, temperature 0.5", [shares(0.5), r(info_nce(0.8, [0.3, 0.1], 0.5))],[0.619, 0.228, 0.153, 0.479])
check("infonce, temperature 0.1", [shares(0.1), r(info_nce(0.8, [0.3, 0.1], 0.1))],[0.992, 0.007, 0.001, 0.008])
check("pull and push", [r(nudge(lambda x: distance(A, (x, 1)), 2)), r(nudge(lambda y: -distance(A, (1, y)), 2.5))],[1, -1])
check("check yourself", [contrastive(0.2, False), max(0, 2 - 2.5 + 1)],[0.64, 0.5])

finish()
