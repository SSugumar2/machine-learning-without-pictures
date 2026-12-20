# Checks every number in 16-convolutional-networks/04-pooling.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
X = np.array([[1, 3, 2, 0], [4, 6, 1, 1], [0, 2, 5, 7], [1, 1, 8, 2]], float)


def pool(x, f):
    return np.array([[f(x[i:i + 2, j:j + 2]) for j in (0, 2)] for i in (0, 2)])


check("max pooling 2 by 2", pool(X, np.max).ravel().tolist(),[6, 2, 2, 8])
check("average pooling 2 by 2", pool(X, np.mean).ravel().tolist(),[3.5, 1, 1, 5.5])
check("global average and global max", [float(X.mean()), float(X.max())],[2.75, 8])
check("7 by 7 by 512 to a vector: global average gives, flatten gives", [512, 7 * 7 * 512],[512, 25088])
check("parameters of a dense layer to 1000 classes after each", [(512 + 1) * 1000, (7 * 7 * 512 + 1) * 1000],[513000, 25089000])
check("check yourself", [max(2, 9, 4, 1), (2 + 9 + 4 + 1) / 4],[9, 4])

finish()
