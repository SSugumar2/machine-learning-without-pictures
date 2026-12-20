# Checks every number in 07-neighbours-probability-and-margins/01-distance-measures.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


ASHA, BEN = (1, 2), (4, 6)


def minkowski(a, b, p):
    return sum(abs(x - y) ** p for x, y in zip(a, b)) ** (1 / p)


def chebyshev(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b))


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def jaccard(a, b):
    return len(a & b) / len(a | b)


def mahalanobis(a, b, cov):
    (p, q), (s, t) = cov
    det = p * t - q * s
    inv = [[t / det, -q / det], [-s / det, p / det]]
    d = [x - y for x, y in zip(a, b)]
    return math.sqrt(sum(d[i] * inv[i][j] * d[j] for i in range(2) for j in range(2)))


check("euclidean, manhattan, chebyshev", [minkowski(ASHA, BEN, 2), minkowski(ASHA, BEN, 1), chebyshev(ASHA, BEN)],[5, 7, 4])
check("minkowski p 3, p 10", [r(minkowski(ASHA, BEN, 3)), r(minkowski(ASHA, BEN, 10))],[4.498, 4.022])
check("hamming of two answer sheets", hamming([1, 0, 1, 1, 0], [1, 1, 1, 0, 0]),2)
check("hamming of two words", hamming("karolin", "kathrin"),3)
check("cosine of asha and ben", r(cosine_similarity(ASHA, BEN)),0.992)
check("cosine: same direction, right angle, opposite", [r(cosine_similarity((1, 2), (2, 4))), cosine_similarity((3, 0), (0, 4)), r(cosine_similarity((1, 2), (-1, -2)))],[1, 0, -1])
A, B = {"cricket", "music", "chess"}, {"music", "chess", "football"}
check("jaccard similarity and distance", [jaccard(A, B), 1 - jaccard(A, B)],[0.5, 0.5])
check("mahalanobis, columns of different spread", [r(mahalanobis((2, 1), (0, 0), [[4, 0], [0, 1]])), r(math.dist((2, 1), (0, 0)))],[1.414, 2.236])
C = [[1, 0.8], [0.8, 1]]
check("mahalanobis with the correlation and against it", [r(mahalanobis((1, 1), (0, 0), C)), r(mahalanobis((1, -1), (0, 0), C)), r(math.dist((1, 1), (0, 0)))],[1.054, 3.162, 1.414])
# age and salary: raw, then age in decades and salary in ten thousands
raw = {"Ben": (45, 51000), "Chitra": (26, 60000)}
check("nearest to asha before scaling", [r(math.dist((25, 50000), v), 1) for v in raw.values()],[1000.2, 10000])
check("after scaling", [r(math.dist((2.5, 5), (a / 10, s / 10000)), 3) for a, s in raw.values()],[2.002, 1.005])
from scipy.spatial import distance
import numpy as np
check("same as scipy", [r(distance.cosine(ASHA, BEN)), r(distance.mahalanobis((1, -1), (0, 0), np.linalg.inv(C))), distance.chebyshev(ASHA, BEN)],[0.008, 3.162, 4])
check("check yourself", [math.dist((0, 0), (3, 4)), minkowski((0, 0), (3, 4), 1), r(jaccard({"a", "b"}, {"b", "c"}))],[5, 7, 0.333])

finish()
