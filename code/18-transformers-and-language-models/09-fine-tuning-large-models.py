# Checks every number in 18-transformers-and-language-models/09-fine-tuning-large-models.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
d = k = 4096
rr = 8
check("full update of a 4096 by 4096 table, and LoRA with rank 8", [d * k, rr * (d + k)],[16777216, 65536])
check("LoRA share", r(rr * (d + k) / (d * k), 5),0.00391)
W = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
B = np.array([[0.1], [0.0], [0.2]])
A = np.array([[1.0, -1.0, 0.5]])
alpha_over_r = 2.0
W2 = W + alpha_over_r * B @ A
check("merged weight W + 2 B A, row by row", W2.ravel().tolist(),[1.2, -0.2, 0.1, 0, 1, 0, 0.4, -0.4, 1.2])
x = np.array([1.0, 2.0, 3.0])
check("output with the adapter path kept separate, and merged", [(x @ W.T + alpha_over_r * (x @ A.T) @ B.T).tolist(), (x @ W2.T).tolist()],[1.1, 2, 3.2, 1.1, 2, 3.2])
check("adapter with model size 768 and bottleneck 64 (down and up, with biases)", 768 * 64 + 64 + 64 * 768 + 768,99136)
# reward model and DPO
check("preference chance from rewards 2.0 and 0.5", r(1 / (1 + math.exp(-(2.0 - 0.5))), 4),0.8176)
lp_c, lp_r, ref_c, ref_r, beta = -10.0, -12.0, -11.0, -11.5, 0.1
margin = beta * ((lp_c - ref_c) - (lp_r - ref_r))
check("DPO margin and loss", [r(margin, 4), r(-math.log(1 / (1 + math.exp(-margin))), 4)],[0.15, 0.621])
prompt, answer = 20, 30
check("instruction tuning: tokens seen, tokens that count in the loss", [prompt + answer, answer],[50, 30])
check("check yourself", [8 * (1024 + 1024), r(1 / (1 + math.exp(0)), 1)],[16384, 0.5])

finish()
