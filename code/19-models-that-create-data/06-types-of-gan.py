# Checks every number in 19-models-that-create-data/06-types-of-gan.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge, solve
import math


def r(v, n=3):
    return round(float(v), n) + 0.0


import numpy as np
critic_real = np.array([2.0, 1.5, 2.5])
critic_fake = np.array([-1.0, 0.0, -0.5])
check("WGAN critic loss: mean fake minus mean real", r(float(critic_fake.mean() - critic_real.mean()), 4),-2.5)
check("WGAN generator loss: minus mean fake", r(float(-critic_fake.mean()), 4),0.5)
wts = np.array([0.3, -0.05, 0.02, -0.4])
check("weight clipping to 0.01", np.clip(wts, -0.01, 0.01).tolist(),[0.01, -0.01, 0.01, -0.01])
grad_norms = np.array([1.3, 0.8, 1.0])
check("gradient penalty, lambda 10, for slope sizes 1.3, 0.8, 1.0", r(float(10 * ((grad_norms - 1) ** 2).mean()), 4),0.4333)
check("conditional: noise 100 plus a one-hot label of 10 classes", 100 + 10,110)
x = np.array([0.2, 0.8])
G = lambda v: v * 2.0      # horse to zebra
F = lambda v: v * 0.45     # zebra back to horse
check("CycleGAN: there and back, and the cycle loss", [r(v, 3) for v in F(G(x))] + [r(float(np.abs(F(G(x)) - x).sum()), 3)],[0.18, 0.72, 0.1])
check("DCGAN generator sizes: 4, 8, 16, 32, 64", [4 * 2 ** k for k in range(5)],[4, 8, 16, 32, 64])
feat_real, feat_fake = np.array([0.5, 1.0, 0.2]), np.array([0.4, 1.2, 0.2])
check("SRGAN perceptual loss: squared distance between feature lists", r(float(((feat_real - feat_fake) ** 2).mean()), 4),0.0167)
content = np.array([1.0, 3.0, 5.0])
ys, yb = 2.0, 1.0
norm = (content - content.mean()) / content.std()
check("StyleGAN AdaIN: normalised, then style scale 2 and shift 1", [r(v, 4) for v in norm] + [r(v, 4) for v in ys * norm + yb],[-1.2247, 0, 1.2247, -1.4495, 1, 3.4495])
check("check yourself", [r(float(np.mean([1.0, 3.0]) - np.mean([0.0, 2.0])), 1), r(10 * (1.5 - 1) ** 2, 1)],[1, 2.5])

finish()
