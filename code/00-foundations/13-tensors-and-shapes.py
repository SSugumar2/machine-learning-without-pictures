# Checks every number in 00-foundations/13-tensors-and-shapes.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

import numpy as np

t = np.array([[1, 2, 3], [4, 5, 6]])
check("shape", t.shape, [2, 3])
check("sum over axis 0 and 1", [t.sum(axis=0), t.sum(axis=1)], [5, 7, 9, 6, 15])
check("reshape", t.reshape(3, 2), [[1, 2], [3, 4], [5, 6]])
check("transpose is different", t.T, [[1, 4], [2, 5], [3, 6]])
check("add a row", t + np.array([10, 20, 30]), [[11, 22, 33], [14, 25, 36]])
check("add a column", t + np.array([[100], [200]]), [[101, 102, 103], [204, 205, 206]])
def fits(a, b):
    try:
        return list(np.broadcast_shapes(a, b))
    except ValueError:
        return False
check("broadcast shapes", [fits((2, 3), (3,)), fits((2, 3), (2, 1)), fits((32, 1, 10), (5, 10)), fits((2, 3), (2,))], [2, 3, 2, 3, 32, 5, 10, False])
check("count of numbers", [32 * 28 * 28 * 1, 32 * 28 * 28 * 3, 28 * 28, 16 * 50 * 300], [25088, 75264, 784, 240000])
x = np.zeros((32, 784))
h = x @ np.zeros((784, 128)) + np.zeros(128)
o = h @ np.zeros((128, 10)) + np.zeros(10)
check("shape list", [h.shape, o.shape], [32, 128, 32, 10])
check("parameters", [784 * 128, 784 * 128 + 128, 128 * 10 + 10, 100480 + 1290], [100352, 100480, 1290, 101770])
check("check yourself", [(np.zeros((8, 20)) @ np.zeros((20, 5))).shape, 20 * 5 + 5], [8, 5, 105])
check("steps shown", [128 * 10, (784 + 1) * 128], [1280, 100480])

finish()
