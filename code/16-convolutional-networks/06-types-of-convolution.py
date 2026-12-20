# Checks every number in 16-convolutional-networks/06-types-of-convolution.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
# 1 by 1 convolution: at each position, mix 3 channels into 2
pixel = np.array([0.5, 1.0, 2.0])
W = np.array([[1.0, 0.0], [0.5, 1.0], [0.0, -1.0]])
check("one pixel, 3 channels to 2", (pixel @ W).tolist(),[1, -1])


def standard(k, cin, cout):
    return k * k * cin * cout


def grouped(k, cin, cout, g):
    return k * k * (cin // g) * (cout // g) * g


def separable(k, cin, cout):
    return k * k * cin + cin * cout


check("3 by 3, 64 to 128: standard, 4 groups, depthwise separable (weights only)", [standard(3, 64, 128), grouped(3, 64, 128, 4), separable(3, 64, 128)],[73728, 18432, 8768])
check("separable share of standard", r(separable(3, 64, 128) / standard(3, 64, 128), 3),0.119)
check("1 by 1 to shrink 256 channels to 64, then 3 by 3 64 to 64, against 3 by 3 256 to 256", [standard(1, 256, 64) + standard(3, 64, 64) + standard(1, 64, 256), standard(3, 256, 256)],[69632, 589824])
img = np.arange(18, dtype=float).reshape(2, 3, 3)
dw = np.array([(img[c] * np.ones((3, 3)) / 9).sum() for c in range(2)])
check("depthwise step on a 3 by 3 window, 2 channels (average kernels)", dw.tolist(),[4, 13])
check("then pointwise 1 by 1 to one output with weights (1, -1)", float(dw @ np.array([1, -1.0])),-9)
check("check yourself", [standard(1, 512, 128), separable(3, 32, 32)],[65536, 1312])

finish()
