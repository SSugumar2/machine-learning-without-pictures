# Checks every number in 16-convolutional-networks/03-padding-stride-dilation-and-output-size.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


def out_size(n, k, p=0, s=1, d=1):
    return (n + 2 * p - d * (k - 1) - 1) // s + 1


check("28, k 3, no padding", out_size(28, 3),26)
check("28, k 3, padding 1 ('same')", out_size(28, 3, p=1),28)
check("28, k 3, padding 1, stride 2", out_size(28, 3, p=1, s=2),14)
check("7, k 3, stride 2", out_size(7, 3, s=2),3)
check("7, k 3, dilation 2 (covers 5)", out_size(7, 3, d=2),3)
check("224, k 7, padding 3, stride 2", out_size(224, 7, p=3, s=2),112)
check("5, k 3, stride 2, padding 1: positions of the window starts", [i * 2 - 1 for i in range(out_size(5, 3, p=1, s=2))],[-1, 1, 3])


def receptive(layers):
    rf, jump = 1, 1
    for k, s, d in layers:
        rf += (k - 1) * d * jump
        jump *= s
    return rf


check("receptive field of 1, 2, 3, 5 stacked 3 by 3 layers", [receptive([(3, 1, 1)] * n) for n in (1, 2, 3, 5)],[3, 5, 7, 11])
check("3 by 3, then 2 by 2 pool stride 2, then 3 by 3", receptive([(3, 1, 1), (2, 2, 1), (3, 1, 1)]),8)
check("three 3 by 3 layers with dilation 1, 2, 4", receptive([(3, 1, 1), (3, 1, 2), (3, 1, 4)]),15)
check("weights: one 7 by 7 against three 3 by 3, 64 channels, no bias", [7 * 7 * 64 * 64, 3 * 3 * 3 * 64 * 64],[200704, 110592])
check("check yourself", [out_size(32, 5), out_size(32, 5, p=2, s=2), receptive([(3, 1, 1)] * 4)],[28, 16, 9])

finish()
