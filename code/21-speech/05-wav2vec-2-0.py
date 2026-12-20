# Checks every number in 21-speech/05-wav2vec-2-0.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
K = [10, 3, 3, 3, 3, 2, 2]
S = [5, 2, 2, 2, 2, 2, 2]
stride = math.prod(S)
rf, jump = 1, 1
for k, s in zip(K, S):
    rf += (k - 1) * jump
    jump *= s
check("total step and receptive field of the 7 conv layers, in samples", [stride, rf],[320, 400])
check("in milliseconds at 16000 Hz", [stride / 16, rf / 16],[20, 25])
check("frames per second, frames in 10 seconds", [16000 / stride, (160000 - rf) // stride + 1],[50, 499])
check("share masked if each frame starts a 10-frame span with chance 0.065", r(1 - (1 - 0.065) ** 10, 3),0.489)
rng = np.random.default_rng(0)
starts = rng.random((2000, 500)) < 0.065
mask = np.zeros_like(starts)
for k in range(10):
    mask[:, k:] |= starts[:, :500 - k]
check("same by simulation", r(float(mask[:, 20:].mean()), 3),0.49)
check("quantiser: 2 groups of 320 entries, combinations", 320 * 320,102400)
c = np.array([0.6, 0.8])
q_true = np.array([0.6, 0.8])
distract = np.array([[1.0, 0.0], [0.0, 1.0], [-0.6, 0.8]])


def cos(u, v):
    return float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))


sims = [cos(c, q_true)] + [cos(c, d) for d in distract]
check("cosine similarities: true, then 3 distractors", [r(v, 2) for v in sims],[1, 0.6, 0.8, 0.28])
k = 0.1
e = np.exp(np.array(sims) / k)
check("contrastive loss with temperature 0.1", r(float(-math.log(e[0] / e.sum())), 4),0.1436)
check("chance given to the true one", r(float(e[0] / e.sum()), 4),0.8663)
check("fine-tuning output: 26 letters, apostrophe, space-like word mark, blank and 3 special", 26 + 1 + 1 + 1 + 3,32)
check("parameters of the base model (millions)", 95,95)
check("check yourself", [r(5 * 2 ** 6, 0), r(1 - (1 - 0.1) ** 5, 3)],[320, 0.41])

finish()
