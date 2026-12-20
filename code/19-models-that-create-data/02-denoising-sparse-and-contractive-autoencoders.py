# Checks every number in 19-models-that-create-data/02-denoising-sparse-and-contractive-autoencoders.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
x = np.array([1.0, 0.0, 1.0, 0.0])
noisy = np.array([0.8, 0.3, 1.0, 0.0])
W = np.array([[0.5, -0.2], [0.1, 0.4], [0.5, -0.2], [-0.3, 0.1]])   # 4 inputs to 2 code numbers
V = W.T                                                                # decoder tied to the encoder


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def encode(v):
    return sigmoid(v @ W)


def decode(h):
    return sigmoid(h @ V)


h = encode(noisy)
out = decode(h)
check("denoising: code from the noisy input", [r(v, 4) for v in h],[0.7171, 0.4403])
check("rebuilt", [r(v, 4) for v in out],[0.5672, 0.5616, 0.5672, 0.4573])
check("denoising loss against the clean input, and plain loss against the noisy input", [r(float(((out - x) ** 2).sum()), 4), r(float(((out - noisy) ** 2).sum()), 4)],[0.8992, 0.5191])
hc = encode(x)
check("sparse: L1 penalty on the code, lambda 0.1", r(0.1 * float(np.abs(hc).sum()), 4),0.1132)
rho = 0.05
rho_hat = hc
kl = float((rho * np.log(rho / rho_hat) + (1 - rho) * np.log((1 - rho) / (1 - rho_hat))).sum())
check("sparse: average activations and KL penalty towards 0.05", [r(v, 4) for v in rho_hat] + [r(kl, 4)],[0.7311, 0.4013, 1.3992])
J = (hc * (1 - hc))[:, None] * W.T
check("contractive: encoder slope table, row by row", [r(v, 4) for v in J.ravel()],[0.0983, 0.0197, 0.0983, -0.059, -0.0481, 0.0961, -0.0481, 0.024])
check("contractive penalty: sum of squares of the slope table", r(float((J ** 2).sum()), 5),0.03763)
eps = 1e-6
Jn = np.array([[(encode(x + eps * np.eye(4)[j])[i] - encode(x - eps * np.eye(4)[j])[i]) / (2 * eps) for j in range(4)] for i in range(2)])
check("nudge test of the slope table", [r(v, 4) for v in Jn.ravel()],[0.0983, 0.0197, 0.0983, -0.059, -0.0481, 0.0961, -0.0481, 0.024])
check("check yourself", [r(0.1 * (0.5 + 0.2 + 0.0), 2)],0.07)

finish()
