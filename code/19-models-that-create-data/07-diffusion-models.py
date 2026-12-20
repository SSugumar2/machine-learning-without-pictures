# Checks every number in 19-models-that-create-data/07-diffusion-models.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
T = 1000
betas = np.linspace(1e-4, 0.02, T)
alphas = 1 - betas
abar = np.cumprod(alphas)
check("beta at steps 1, 500, 1000", [r(betas[0], 5), r(betas[499], 5), r(betas[-1], 5)],[0.0001, 0.01004, 0.02])
check("how much of the original remains (alpha bar) at steps 1, 100, 500, 1000", [r(abar[0], 4), r(abar[99], 4), r(abar[499], 4), r(abar[-1], 6)],[0.9999, 0.897, 0.0786, 4e-05])
x0, eps = 2.0, -0.5
xt = [r(math.sqrt(abar[t - 1]) * x0 + math.sqrt(1 - abar[t - 1]) * eps, 4) for t in (1, 100, 500, 1000)]
check("x at steps 1, 100, 500, 1000 for x0 2 and noise -0.5", xt,[1.9949, 1.7338, 0.0807, -0.4873])
t = 500
x500 = math.sqrt(abar[t - 1]) * x0 + math.sqrt(1 - abar[t - 1]) * eps
x0_back = (x500 - math.sqrt(1 - abar[t - 1]) * eps) / math.sqrt(abar[t - 1])
check("if the network guesses the noise exactly, x0 is recovered", r(x0_back, 6),2)
guess = -0.4
check("training loss: (guess - true noise)^2", r((guess - eps) ** 2, 4),0.01)
x0_est = (x500 - math.sqrt(1 - abar[t - 1]) * guess) / math.sqrt(abar[t - 1])
check("x0 estimated from a slightly wrong guess", r(x0_est, 4),1.6576)
rng = np.random.default_rng(0)
xs = math.sqrt(abar[-1]) * 2.0 + math.sqrt(1 - abar[-1]) * rng.normal(size=100000)
check("at step 1000 the data looks like pure noise: mean and spread", [r(float(xs.mean()), 2), r(float(xs.std()), 2)],[0.01, 1])
check("check yourself", [r(math.sqrt(0.25) * 4 + math.sqrt(0.75) * 0, 2)],2)

finish()
