# Checks every number in 19-models-that-create-data/05-gan.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
rng = np.random.default_rng(0)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# one batch by hand: discriminator D(x) = sigmoid(w x + c)
w, c = 1.0, -2.0
real = np.array([3.5, 4.0, 4.5])
fake = np.array([0.5, 1.0, 1.5])
d_real, d_fake = sigmoid(w * real + c), sigmoid(w * fake + c)
check("D on real and fake", [r(v, 4) for v in d_real] + [r(v, 4) for v in d_fake],[0.8176, 0.8808, 0.9241, 0.1824, 0.2689, 0.3775])
d_loss = float(-(np.log(d_real).mean() + np.log(1 - d_fake).mean()))
g_loss_sat = float(np.log(1 - d_fake).mean())
g_loss_ns = float(-np.log(d_fake).mean())
check("discriminator loss, generator loss (original), generator loss (non-saturating)", [r(d_loss, 4), r(g_loss_sat, 4), r(g_loss_ns, 4)],[0.4653, -0.3296, 1.3296])
check("slopes of the two generator losses with respect to D at D 0.1", [r(-1 / (1 - 0.1), 3), r(-1 / 0.1, 3)],[-1.111, -10])
check("best possible D when real and fake densities are 0.3 and 0.1", 0.3 / (0.3 + 0.1),0.75)
check("value of the game at the end: D 0.5 everywhere", r(2 * math.log(0.5), 4),-1.3863)
# a tiny GAN in one dimension: real data normal with mean 4, spread 0.5
a, b = 1.0, 0.0                 # generator x = a z + b
w1, w2, cc = 0.0, 0.0, 0.0      # discriminator sigmoid(w1 x + w2 x^2 + cc)
lr = 0.02
for step in range(4000):
    xr = rng.normal(4, 0.5, 64)
    z = rng.normal(0, 1, 64)
    xf = a * z + b
    for xs, target in ((xr, 1.0), (xf, 0.0)):
        dd = sigmoid(w1 * xs + w2 * xs ** 2 + cc)
        gz = dd - target
        w1 -= lr * float((gz * xs).mean())
        w2 -= lr * float((gz * xs ** 2).mean()) * 0.1
        cc -= lr * float(gz.mean())
    dd = sigmoid(w1 * xf + w2 * xf ** 2 + cc)
    gx = -(1 - dd) * (w1 + 2 * w2 * xf)        # non-saturating generator loss, slope with respect to x
    a -= lr * float((gx * z).mean())
    b -= lr * float(gx.mean())
samples = a * rng.normal(0, 1, 10000) + b
check("after training: generator mean and spread", [r(float(samples.mean()), 1), r(float(abs(samples.std())), 1)],[4.1, 0])
check("check yourself", [r(0.6 / (0.6 + 0.2), 2), r(-math.log(0.5), 3)],[0.75, 0.693])

finish()
