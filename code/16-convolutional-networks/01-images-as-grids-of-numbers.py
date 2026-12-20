# Checks every number in 16-convolutional-networks/01-images-as-grids-of-numbers.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
G = np.array([[0, 50, 100, 150], [0, 50, 100, 150], [255, 255, 0, 0], [255, 255, 0, 0]], float)
check("grey image: row 1, row 3", [G[0].tolist(), G[2].tolist()],[0, 50, 100, 150, 255, 255, 0, 0])
check("pixel at (row 3, column 2), counting from 1", G[2, 1],255)
check("scaled to 0..1, row 1", [r(v, 3) for v in (G / 255)[0]],[0, 0.196, 0.392, 0.588])
z = (G - G.mean()) / G.std()
check("mean and spread, then standardised row 1", [r(G.mean(), 3), r(G.std(), 3)] + [r(v, 3) for v in z[0]],[101.25, 101.881, -0.994, -0.503, -0.012, 0.479])
C = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 255]]], float)
check("colour image shape: rows, columns, channels", list(C.shape),[2, 2, 3])
check("channels first shape", list(np.transpose(C, (2, 0, 1)).shape),[3, 2, 2])
grey = C @ np.array([0.299, 0.587, 0.114])
check("to grey: red, green, blue, white pixels", [r(v, 2) for v in grey.ravel()],[76.24, 149.69, 29.07, 255])
check("numbers in a 224 by 224 colour image, and a batch of 32", [224 * 224 * 3, 32 * 224 * 224 * 3],[150528, 4816896])
check("check yourself", [r(128 / 255, 3), 28 * 28],[0.502, 784])

finish()
