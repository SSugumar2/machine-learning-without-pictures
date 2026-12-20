# Checks every number in 19-models-that-create-data/04-variational-autoencoder.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
from scipy.integrate import quad
mu, logvar = 0.8, math.log(0.25)
sigma = math.exp(0.5 * logvar)
check("encoder says: mean, log variance, spread", [mu, r(logvar, 4), sigma],[0.8, -1.3863, 0.5])
eps = [0.5, -1.2, 0.0]
check("samples z = mean + spread * eps for eps 0.5, -1.2, 0", [mu + sigma * e for e in eps],[1.05, 0.2, 0.8])


def kl(m, s):
    return 0.5 * (m * m + s * s - 1 - math.log(s * s))


check("KL to a standard normal", r(kl(mu, sigma), 4),0.6381)


def q(z):
    return math.exp(-(z - mu) ** 2 / (2 * sigma ** 2)) / math.sqrt(2 * math.pi * sigma ** 2)


def p(z):
    return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


num = quad(lambda z: q(z) * math.log(q(z) / p(z)), -10, 10)[0]
check("KL by numerical integration", r(num, 4),0.6381)
check("KL for mean 0, spread 1, and for mean 2, spread 1", [kl(0, 1), kl(2, 1)],[0, 2])
x, x_hat = np.array([1.0, 0.0, 1.0]), np.array([0.9, 0.2, 0.7])
rec = float(((x - x_hat) ** 2).sum())
check("reconstruction error and total loss", [r(rec, 4), r(rec + kl(mu, sigma), 4)],[0.14, 0.7781])
check("check yourself", [r(kl(1, 1), 2), r(0.0 + 2.0 * 1.5, 1)],[0.5, 3])

finish()
