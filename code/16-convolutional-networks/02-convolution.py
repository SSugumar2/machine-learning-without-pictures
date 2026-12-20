# Checks every number in 16-convolutional-networks/02-convolution.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
from scipy.signal import correlate, correlate2d


def conv2d(img, k):
    kh, kw = k.shape
    out = np.zeros((img.shape[0] - kh + 1, img.shape[1] - kw + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = (img[i:i + kh, j:j + kw] * k).sum()
    return out


x1 = np.array([1, 2, 3, 4, 5], float)
check("1D: signal 1..5 with kernel (1, 0, -1)", [r(v) for v in correlate(x1, np.array([1, 0, -1.0]), mode="valid")],[-2, -2, -2])
IMG = np.array([[10, 10, 10, 0, 0], [10, 10, 10, 0, 0], [10, 10, 10, 0, 0], [10, 10, 10, 0, 0]], float)
V = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], float)
H = V.T
out = conv2d(IMG, V)
check("vertical edge kernel: output shape and values", [list(out.shape)] + out.ravel().tolist(),[2, 3, 0, 30, 30, 0, 30, 30])
check("by hand at (1, 2): window and sum", [IMG[0:3, 1:4].ravel().tolist(), float((IMG[0:3, 1:4] * V).sum())],[10, 10, 0, 10, 10, 0, 10, 10, 0, 30])
check("horizontal edge kernel on the same image", conv2d(IMG, H).ravel().tolist(),[0, 0, 0, 0, 0, 0])
check("same as scipy", correlate2d(IMG, V, mode="valid").ravel().tolist(),[0, 30, 30, 0, 30, 30])
# two channels in, one filter with one 2 by 2 kernel per channel
A = np.array([[1, 2], [3, 4]], float)
B = np.array([[0, 1], [1, 0]], float)
KA = np.array([[1, 0], [0, 1]], float)
KB = np.array([[1, 1], [1, 1]], float)
check("two channels: each part and the total with bias 0.5", [float((A * KA).sum()), float((B * KB).sum()), float((A * KA).sum() + (B * KB).sum() + 0.5)],[5, 2, 7.5])
check("parameters: 3 by 3, 3 channels in, 16 filters", (3 * 3 * 3 + 1) * 16,448)
check("parameters: 3 by 3, 64 in, 128 out", (3 * 3 * 64 + 1) * 128,73856)
check("a dense layer from a 32 by 32 by 3 image to 16 outputs", (32 * 32 * 3 + 1) * 16,49168)
check("check yourself", [conv2d(np.array([[1, 2], [3, 4.0]]), np.array([[1, 1], [1, 1.0]])).ravel().tolist(), (5 * 5 * 1 + 1) * 6],[10, 156])

finish()
