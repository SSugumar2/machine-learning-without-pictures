# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
# A tiny neural network in NumPy, shared by the walkthroughs in 15-training-deep-networks-well.
# Every file there trains the same network, with and without one idea.
import numpy as np


def make_data(n, seed, flip=0.0, shift=0.0):
    """Points in a square. The class is whether a point lies above a wavy border.
    flip: share of labels turned wrong, to act as noise. shift: moves the border up."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 2))
    y = (X[:, 1] > 0.5 * np.sin(3 * X[:, 0]) + shift).astype(float)
    if flip:
        f = rng.random(n) < flip
        y[f] = 1 - y[f]
    return X, y.reshape(-1, 1)


def init(sizes, seed, scale=1.0):
    """He starting weights, multiplied by scale."""
    rng = np.random.default_rng(seed)
    return [(rng.normal(0, scale * np.sqrt(2 / a), size=(a, b)), np.zeros(b)) for a, b in zip(sizes, sizes[1:])]


def forward(params, X, keep=1.0, rng=None, train=False, skip=False):
    acts, masks = [X], []
    a = X
    for i, (W, b) in enumerate(params):
        z = a @ W + b
        if i < len(params) - 1:
            new = np.maximum(z, 0)
            if skip and new.shape == a.shape:
                new = a + new
            a = new
            if train and keep < 1:
                m = (rng.random(a.shape) < keep) / keep
                a = a * m
                masks.append(m)
            else:
                masks.append(None)
        else:
            a = 1 / (1 + np.exp(-z))
        acts.append(a)
    return acts, masks


def bce(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def grads(params, acts, masks, y, skip=False):
    """Backpropagation for the network above. Returns (dW, db) for every layer."""
    g = [None] * len(params)
    d = (acts[-1] - y) / len(y)          # sigmoid with cross-entropy: prediction minus target
    extra = 0.0                          # gradient arriving along a skip connection
    for i in range(len(params) - 1, -1, -1):
        W, b = params[i]
        g[i] = (acts[i].T @ d, d.sum(0))
        if i == 0:
            break
        da = d @ W.T + extra             # gradient at the output of hidden layer i - 1
        if masks[i - 1] is not None:
            da = da * masks[i - 1]
        Wp, bp = params[i - 1]
        z = acts[i - 1] @ Wp + bp
        extra = da if skip and acts[i].shape == acts[i - 1].shape else 0.0
        d = da * (z > 0)
    return g


def train(sizes, data, steps=6000, rate=0.2, l2=0.0, l1=0.0, decay=0.0, keep=1.0, jitter=0.0,
          skip=False, start=None, freeze=0, seed=0, every=500, scale=1.0):
    """Full-batch gradient descent. Returns the final weights and a log of
    (step, train loss, validation loss, train accuracy, validation accuracy)."""
    (Xt, yt), (Xv, yv) = data
    params = [(W.copy(), b.copy()) for W, b in start] if start else init(sizes, seed, scale)
    rng = np.random.default_rng(seed + 1)
    log = []
    for s in range(steps + 1):
        if s % every == 0:
            pt = forward(params, Xt, skip=skip)[0][-1]
            pv = forward(params, Xv, skip=skip)[0][-1]
            log.append((s, bce(pt, yt), bce(pv, yv), float(((pt > 0.5) == yt).mean()), float(((pv > 0.5) == yv).mean())))
        if s == steps:
            break
        X = Xt + rng.normal(0, jitter, Xt.shape) if jitter else Xt
        acts, masks = forward(params, X, keep, rng, train=True, skip=skip)
        g = grads(params, acts, masks, yt, skip=skip)
        new = []
        for k, ((W, b), (gW, gb)) in enumerate(zip(params, g)):
            if k < freeze:
                new.append((W, b))
                continue
            gW = gW + l2 * W + l1 * np.sign(W)
            W = W - rate * gW - rate * decay * W
            b = b - rate * gb
            new.append((W, b))
        params = new
    return params, log


def accuracy(params, data, skip=False):
    X, y = data
    return float(((forward(params, X, skip=skip)[0][-1] > 0.5) == y).mean())
