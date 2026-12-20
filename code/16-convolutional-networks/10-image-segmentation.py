# Checks every number in 16-convolutional-networks/10-image-segmentation.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
TRUTH = np.array([[0, 0, 1, 1], [0, 1, 1, 1], [0, 1, 1, 0], [0, 0, 0, 0]])
PRED = np.array([[0, 1, 1, 1], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]])
tp = int(((PRED == 1) & (TRUTH == 1)).sum())
fp = int(((PRED == 1) & (TRUTH == 0)).sum())
fn = int(((PRED == 0) & (TRUTH == 1)).sum())
check("true positive, false positive, false negative pixels", [tp, fp, fn],[6, 1, 1])
check("pixel accuracy", float((PRED == TRUTH).mean()),0.875)
check("IoU and Dice", [r(tp / (tp + fp + fn), 3), r(2 * tp / (2 * tp + fp + fn), 3)],[0.75, 0.857])
check("Dice from IoU: 2 IoU / (1 + IoU)", r(2 * (tp / (tp + fp + fn)) / (1 + tp / (tp + fp + fn)), 3),0.857)
# a small U-Net, shapes only, input 64 by 64 by 1
shapes = []
h, c = 64, 1
for out in (16, 32, 64):
    c = out
    shapes.append(("down", h, c))
    h //= 2
shapes.append(("bottom", h, 128))
c = 128
skip_ch = [64, 32, 16]
for s in skip_ch:
    h *= 2
    shapes.append(("up then join", h, s + s))
    c = s
check("U-Net levels: (stage, size, channels)", [list(t) for t in shapes],['down', 64, 16, 'down', 32, 32, 'down', 16, 64, 'bottom', 8, 128, 'up then join', 16, 128, 'up then join', 32, 64, 'up then join', 64, 32])

# RoI Align: bilinear value at (1.5, 2.25) on a 3 by 4 grid
GRID = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], float)
y, x = 1.5, 2.25
y0, x0 = int(y), int(x)
fy, fx = y - y0, x - x0
val = (GRID[y0, x0] * (1 - fy) * (1 - fx) + GRID[y0, x0 + 1] * (1 - fy) * fx + GRID[y0 + 1, x0] * fy * (1 - fx) + GRID[y0 + 1, x0 + 1] * fy * fx)
check("RoI Align sample at row 1.5, column 2.25", r(val, 4),9.25)
check("check yourself", [r(2 * 0.5 / 1.5, 3)],0.667)

finish()
